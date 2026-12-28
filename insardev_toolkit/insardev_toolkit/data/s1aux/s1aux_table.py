# ----------------------------------------------------------------------------
# insardev_toolkit
#
# This file is part of the InSARdev project: https://InSAR.dev
#
# Copyright (c) 2026, Alexey Pechnikov
#
# See the LICENSE file in the insardev_toolkit directory for license terms.
# ----------------------------------------------------------------------------
"""
Writes s1aux.json of this folder: the Sentinel-1 instrument calibration constants of RAW focusing, from every AUX_INS and
AUX_ITC product of the SAR Mission Performance Cluster archive (https://sar-mpc.eu/api/v1/).

1. Lists AUX_INS and AUX_ITC through the public JSON API (pages followed by 'next') and downloads each product zip into
   the download folder (kept files are reused); each zip's MD5 is checked against the listing's 'hash'.
2. Reads each zip's data/s1?-aux-ins.xml or s1?-aux-itc.xml, keeping the source's decimal strings:
   AUX_INS deltaTGuard1, deltaTSuppr, deltaTXLatch, swstBias and azimuthTimeBias (one value over all swaths and
   polarisations, asserted), pgPccParamsList per polarisation (one list over all swaths in the applicable products,
   asserted) and pgReference per polarisation and swath (the complex PG product of reference [re, im] that ESA's L1
   normalises the measured PG product by: real for a co-pol, the cross-pol's of one phase over its swaths) and
   rxVariationCorrectionParams per swath and receive polarisation (gainTrendCoefficients, gainOvershootCoefficients: the
   receiver gain across the receive window); AUX_ITC instrumentTimingCalibrationReference rangeCalibration,
   azimuthCalibration and the count of nonzero per-swath offsets.
3. Per unit, the applicable product at time t is the newest generation (the G time of the name) among the products
   with validity_start <= t < validity_stop; at every validity start the applicable AUX_INS and AUX_ITC are taken,
   and an interval starts where any kept value changes. itc_applied: the AUX_ITC values count only when the AUX_INS
   carries no timing calibration of its own (azimuthTimeBias zero); an AUX_INS with a nonzero azimuthTimeBias holds the
   calibration that ESA moved there from AUX_ITC (S1C, S1D), so adding the AUX_ITC would count it twice.
4. ins_timing: swstBias and azimuthTimeBias of every listed AUX_INS product by name (null where the product lacks the
   value), older generations included, so that the timing an SLC's IPF applied is found from the AUX_INS named in its
   manifest.
5. ins_timing also holds each AUX_INS of UNLISTED_INS: a product that SLC manifests name but the archive no longer lists,
   with the timing of the listed product that the published record shows it shares (asserted: the name is not listed,
   that product is, and every listed product of the unit with a timing carries the same swstBias and azimuthTimeBias,
   so a change of the unit's timing or a relisted name fails here and the entry is reviewed); ins_timing_unlisted
   records each entry's timing_of, source and reason, and checksums holds its name with null, the one documented case of
   a product without an md5. The intervals of 3 use the listed products only.
Usage: python3.13 -I s1aux_table.py <download folder> [outdir]   (outdir defaults to this folder)
Sources and their terms: README.md and LICENSE in this folder. insardev_toolkit does not import this file.
"""
import datetime
import hashlib
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

import requests

from insardev_toolkit.HTTP import _NetrcFreeSession

API = 'https://sar-mpc.eu/api/v1/?product_type={}'
KINDS = ('AUX_INS', 'AUX_ITC')
FIELDS = ('product_name', 'physical_name', 'validity_start', 'validity_stop', 'creation_date', 'hash', 'size',
          'remote_url')

# The S1A SLC products of 2025-01..2025-10 name S1A_AUX_INS_V20231201T000000_G20250116T092837 in their manifest, but the
# archive (the SAR-MPC API, CDSE and ASF s1qc) no longer lists that generation: for validity V20231201 it lists only
# G20251015T084505. Its predecessor, the AUX_INS that the S1A SLC products of 2023-12..2025-01 name in their manifest
# (measured on the ASF burst manifests of 2023-12-15, 2024-06-14, 2024-12-10 and 2025-01-10), is
# S1A_AUX_INS_V20190228T092500_G20211103T111906, which is listed, with validity V20190228: the archive lists no
# generation of validity V20231201 older than G20250116. The SAR-MPC Annual Performance Report 2025, section 3.5.1, says:
# "On 16th January 2025, S-1A AUX_INS was updated in order to review PgModel for EW1 to EW5 and IW1 to EW3 for all
# polarization configurations for S1A ICID 7 from Decembre 2023" and "On 15th October 2025, linked to IPF 4.00, this
# version of IPF requiring a change of format of the AUX_INS, the AUX_INS for all units (S-1A, S-1B, S-1C) were upgrade to
# support the introductions of pulseParams by polarization and the onBoardDecimationFilterParams for WV and SM to compute
# inoutbandratio for these modes." So G20250116 carries the timing of its predecessor, and G20251015 left it unchanged.
UNLISTED_INS = {
    'S1A_AUX_INS_V20231201T000000_G20250116T092837': dict(
        timing_of='S1A_AUX_INS_V20231201T000000_G20251015T084505',
        source='SAR-MPC Annual Performance Report 2025 (DI-MPC-APR-0870 v1.1, 2026-05-07), section 3.5.1 AUX_INS: '
               'https://sentiwiki.copernicus.eu/__attachments/a_545cfd6f892e85e75053452297286fa45942e227b34f227a5ca43a804ff438e7/'
               'DI-MPC-APR-0870%20Annual%20Performance%20Report%202025.pdf',
        reason='timing as in its predecessor (S1A_AUX_INS_V20190228T092500_G20211103T111906, the AUX_INS of the S1A '
               'products of 2023-12..2025-01), since the update changed the PG model only ("On 16th January 2025, S-1A '
               'AUX_INS was updated in order to review PgModel for EW1 to EW5 and IW1 to EW3 for all polarization '
               'configurations for S1A ICID 7 from Decembre 2023"); unchanged by G20251015, whose change was the IPF 4.00 '
               'format ("this version of IPF requiring a change of format of the AUX_INS")'),
}


def listing(session):
    rows = []
    for kind in KINDS:
        url = API.format(kind)
        while url:
            r = session.get(url, timeout=60)
            r.raise_for_status()
            j = r.json()
            rows += [dict(kind=kind, **{k: x.get(k) for k in FIELDS}) for x in j['results']]
            url = j.get('next')
    return sorted(rows, key=lambda x: x['product_name'])


def utc(value):
    """An API time as naive UTC ISO text: the listing gives some with a 'Z' and some without, all UTC."""
    t = datetime.datetime.fromisoformat(value.replace('Z', '+00:00'))
    if t.tzinfo is not None:
        t = t.astimezone(datetime.timezone.utc).replace(tzinfo=None)
    return t.isoformat()


def fetch(session, row, folder):
    path = os.path.join(folder, os.path.basename(row['physical_name']))
    if not os.path.exists(path):
        r = session.get(row['remote_url'], timeout=120)
        r.raise_for_status()
        with open(path + '.part', 'wb') as f:
            f.write(r.content)
        os.replace(path + '.part', path)
    with open(path, 'rb') as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    assert row['hash'] is None or row['hash'].split(':')[-1] == md5, (path, row['hash'], md5)
    return path, md5


def document(path):
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if re.search(r'/data/s1[a-z]-aux-(ins|itc)\.xml$', n)]
        assert len(names) == 1, (path, names)
        return ET.fromstring(z.read(names[0]))


def text(e):
    return None if e is None or e.text is None else e.text.strip()


def uniform(values, what):
    """The one value of a field over all swaths and polarisations (the kept tables carry one per unit)."""
    s = sorted(set(values))
    assert len(s) <= 1, (what, s)
    return s[0] if s else None


def ins_values(root, name):
    v = {}
    for tag in ('deltaTGuard1', 'deltaTSuppr', 'deltaTXLatch'):
        v[tag] = uniform([text(e) for e in root.iter(tag)], (name, tag))
    for tag in ('swstBias', 'azimuthTimeBias'):
        v[tag] = uniform([text(x) for e in root.iter() if e.find('swath') is not None
                          for x in [e.find(tag)] if x is not None], (name, tag))
    pcc = {}
    for e in root.iter():
        lst, swath, pol = e.find('pgPccParamsList'), e.find('swath'), e.find('polarisation')
        if lst is None or swath is None or pol is None:
            continue
        pcc.setdefault(text(pol), set()).add(json.dumps([dict(signal=text(p.find('signal')),
                                                              order=[int(o) for o in text(p.find('order')).split()],
                                                              method=text(p.find('method')))
                                                         for p in lst.findall('pccParams')]))
    v['pgPccParamsList'] = pcc
    ref = {}
    for e in root.iter('internalCalibrationParams'):
        pol, swath = text(e.find('polarisation')), text(e.find('swath'))
        value = [text(e.find('pgReference/re')), text(e.find('pgReference/im'))]
        assert ref.setdefault(pol, {}).setdefault(swath, value) == value, (name, 'pgReference', pol, swath)
    v['pgReference'] = ref
    rx = {}
    for e in root.iter('swathParams'):
        swath = text(e.find('swath'))
        for p in e.findall('rxVariationCorrectionParamsList/rxVariationCorrectionParams'):
            value = [text(p.find('gainTrendCoefficients')), text(p.find('gainOvershootCoefficients'))]
            assert rx.setdefault(swath, {}).setdefault(text(p.find('rxPolarisation')), value) == value, (name, 'rxVariation', swath)
    v['rxVariation'] = rx
    return v


def itc_values(root):
    ref = root.find('.//instrumentTimingCalibrationReference')
    return dict(rangeCalibration=text(ref.find('rangeCalibration')) if ref is not None else None,
                azimuthCalibration=text(ref.find('azimuthCalibration')) if ref is not None else None,
                offsets=sum(1 for _ in root.iter('instrumentTimingCalibrationOffset')),
                offsets_nonzero=sum(float(text(e)) != 0 for t in ('rangeOffset', 'azimuthOffset') for e in root.iter(t)))


def intervals(products):
    def pick(kind, unit, t):
        c = [p for p in products if p['kind'] == kind and p['unit'] == unit
             and p['validity_start'] <= t < p['validity_stop']]
        return max(c, key=lambda p: p['generation']) if c else None

    out = {}
    for unit in sorted({p['unit'] for p in products}):
        rows = []
        for t in sorted({p['validity_start'] for p in products if p['unit'] == unit}):
            ins, itc = pick('AUX_INS', unit, t), pick('AUX_ITC', unit, t)
            if ins is None:
                continue
            v = {k: ins['values'][k] for k in ('swstBias', 'azimuthTimeBias', 'deltaTGuard1', 'deltaTSuppr',
                                                'deltaTXLatch')}
            v['rangeCalibration'] = itc['values']['rangeCalibration'] if itc else None
            v['azimuthCalibration'] = itc['values']['azimuthCalibration'] if itc else None
            v['itc_offsets_nonzero'] = itc['values']['offsets_nonzero'] if itc else None
            # the timing calibration is the AUX_INS one when that carries it (a nonzero azimuthTimeBias: S1C and S1D, whose
            # calibration ESA moved from AUX_ITC into AUX_INS), else the AUX_ITC one (S1A, S1B): never both
            v['itc_applied'] = itc is not None and float(v['azimuthTimeBias'] or 0) == 0
            # the applicable product has one list per polarisation over all swaths (EN, EW, IW, N, S, WV)
            pcc = {pol: json.loads(uniform(lists, (ins['product_name'], 'pgPccParamsList', pol)))
                   for pol, lists in sorted(ins['values']['pgPccParamsList'].items())}
            ref = ins['values']['pgReference']
            rx = ins['values']['rxVariation']
            same = (rows and all(rows[-1][k] == v[k] for k in v) and rows[-1]['pgPccParamsList'] == pcc
                    and rows[-1]['pgReference'] == ref and rows[-1]['rxVariation'] == rx)
            if same:
                continue
            rows.append(dict(start=t, **v, pgPccParamsList=pcc, pgReference=ref, rxVariation=rx, aux_ins=ins['product_name'],
                             aux_itc=itc['product_name'] if itc else None))
        out[unit] = rows
    return out


def main():
    folder = sys.argv[1]
    outdir = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))
    os.makedirs(folder, exist_ok=True)
    session = _NetrcFreeSession()
    session.headers['Accept'] = 'application/json'
    products = []
    for row in listing(session):
        path, md5 = fetch(session, row, folder)
        root = document(path)
        products.append(dict(kind=row['kind'], unit=row['product_name'][:3], product_name=row['product_name'],
                             validity_start=utc(row['validity_start']), validity_stop=utc(row['validity_stop']),
                             generation=re.search(r'_G(\d{8}T\d{6})', row['product_name']).group(1), md5=md5,
                             values=ins_values(root, row['product_name']) if row['kind'] == 'AUX_INS'
                             else itc_values(root)))
    timing = {p['product_name']: {k: p['values'][k] for k in ('swstBias', 'azimuthTimeBias')}
              for p in products if p['kind'] == 'AUX_INS'}
    listed = dict(timing)
    for name, entry in sorted(UNLISTED_INS.items()):
        source = entry['timing_of']
        # a relisted name fails: the entry is removed
        assert name not in listed, (name, 'listed again')
        assert source in listed, (name, source, 'not listed')
        # a listed product of the unit with another timing fails: the entry is reviewed
        unit = [p for p in products if p['kind'] == 'AUX_INS' and p['unit'] == name[:3]
                and p['values']['azimuthTimeBias'] is not None]
        assert all(timing[p['product_name']] == listed[source] for p in unit), \
            (name, sorted({json.dumps(timing[p['product_name']]) for p in unit}))
        timing[name] = dict(listed[source])
    years = sorted({p['validity_start'][:4] for p in products} | {p['generation'][:4] for p in products})
    table = dict(notice=f'Contains modified Copernicus Sentinel data {years[0]}-{years[-1]}',
                 licence='https://cds.climate.copernicus.eu/licences/ec-sentinel',
                 source='https://sar-mpc.eu/api/v1/', fetched=datetime.date.today().isoformat(),
                 rule='newest generation among the products with validity_start <= t < validity_stop',
                 products={k: sum(p['kind'] == k for p in products) for k in KINDS},
                 units=intervals(products),
                 ins_timing=timing,
                 ins_timing_unlisted={name: dict(entry) for name, entry in sorted(UNLISTED_INS.items())},
                 checksums={p['product_name']: p['md5'] for p in products} | {name: None for name in sorted(UNLISTED_INS)})
    with open(os.path.join(outdir, 's1aux.json'), 'w') as f:
        json.dump(table, f, indent=1)
        f.write('\n')
    print(table['products'], {u: len(r) for u, r in table['units'].items()}, '->', os.path.join(outdir, 's1aux.json'))


if __name__ == '__main__':
    main()

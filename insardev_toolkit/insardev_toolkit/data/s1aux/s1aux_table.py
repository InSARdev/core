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

API = 'https://sar-mpc.eu/api/v1/?product_type={}'
KINDS = ('AUX_INS', 'AUX_ITC')
FIELDS = ('product_name', 'physical_name', 'validity_start', 'validity_stop', 'creation_date', 'hash', 'size',
          'remote_url')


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
    session = requests.Session()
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
    years = sorted({p['validity_start'][:4] for p in products} | {p['generation'][:4] for p in products})
    table = dict(notice=f'Contains modified Copernicus Sentinel data {years[0]}-{years[-1]}',
                 licence='https://cds.climate.copernicus.eu/licences/ec-sentinel',
                 source='https://sar-mpc.eu/api/v1/', fetched=datetime.date.today().isoformat(),
                 rule='newest generation among the products with validity_start <= t < validity_stop',
                 products={k: sum(p['kind'] == k for p in products) for k in KINDS},
                 units=intervals(products),
                 ins_timing={p['product_name']: {k: p['values'][k] for k in ('swstBias', 'azimuthTimeBias')}
                             for p in products if p['kind'] == 'AUX_INS'},
                 checksums={p['product_name']: p['md5'] for p in products})
    with open(os.path.join(outdir, 's1aux.json'), 'w') as f:
        json.dump(table, f, indent=1)
        f.write('\n')
    print(table['products'], {u: len(r) for u, r in table['units'].items()}, '->', os.path.join(outdir, 's1aux.json'))


if __name__ == '__main__':
    main()

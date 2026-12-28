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
Writes s1cal.json of this folder: the Sentinel-1 antenna patterns and calibration constants of the TOPS swaths (IW1-IW3,
EW1-EW5), from every AUX_CAL product of the SAR Mission Performance Cluster archive (https://sar-mpc.eu/api/v1/).

1. Lists AUX_CAL through the public JSON API (pages followed by 'next') and downloads each product zip into the download
   folder (kept files are reused); each zip's MD5 is checked against the listing's 'hash'.
2. Reads each zip's data/s1?-aux-cal.xml: per swath and polarisation the elevationAntennaPattern (beamNominalNearRange,
   beamNominalFarRange, elevationAngleIncrement and its values: I Q pairs of count complex values, form 'iq', or count real
   values, form 'real', in the first S1A product), the azimuthAntennaPattern
   and azimuthAntennaElementPattern (azimuthAngleIncrement and values, dB), absoluteCalibrationConstant and
   noiseCalibrationFactor, keeping the source's decimal strings (a values list as its one text).
3. Each distinct pattern is stored once in 'patterns', under the first 16 hex digits of the SHA-256 of its canonical JSON. Per
   unit, the applicable product at time t is the newest generation (the G time of the name) among the products with
   validity_start <= t < validity_stop (the API's times compared as datetimes: some carry a 'Z', some not); at every validity
   start the applicable product is taken, and an interval starts where its values change: the interval maps each swath and
   polarisation to the keys of its three patterns and its two constants.
Usage: python3.13 -I s1cal_table.py <download folder> [outdir]   (outdir defaults to this folder)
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

API = 'https://sar-mpc.eu/api/v1/?product_type=AUX_CAL'
FIELDS = ('product_name', 'physical_name', 'validity_start', 'validity_stop', 'creation_date', 'hash', 'size',
          'remote_url')
SWATHS = ('IW1', 'IW2', 'IW3', 'EW1', 'EW2', 'EW3', 'EW4', 'EW5')


def listing(session):
    rows, url = [], API
    while url:
        r = session.get(url, timeout=60)
        r.raise_for_status()
        j = r.json()
        rows += [{k: x.get(k) for k in FIELDS} for x in j['results']]
        url = j.get('next')
    return sorted(rows, key=lambda x: x['product_name'])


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
        names = [n for n in z.namelist() if re.search(r'/data/s1[a-z]-aux-cal\.xml$', n)]
        assert len(names) == 1, (path, names)
        return ET.fromstring(z.read(names[0]))


def text(e):
    return None if e is None or e.text is None else ' '.join(e.text.split())


def pattern(e, increment):
    """A pattern element as its increment, count and values (the source's text); None without the element."""
    if e is None:
        return None
    values = e.find('values')
    out = {increment: text(e.find(increment)), 'count': values.get('count'), 'values': text(values)}
    for tag in ('beamNominalNearRange', 'beamNominalFarRange'):
        if e.find(tag) is not None:
            out[tag] = text(e.find(tag))
    return out


def cal_values(root, name):
    """{swath: {polarisation: parameter set}} of the TOPS swaths of one product."""
    out = {}
    for p in root.iter('calibrationParams'):
        swath, pol = text(p.find('swath')), text(p.find('polarisation'))
        if swath not in SWATHS:
            continue
        eap = pattern(p.find('elevationAntennaPattern'), 'elevationAngleIncrement')
        # the elevation pattern holds count complex values as I Q pairs ('iq'), or count real values ('real': the first S1A
        # product of 2014-04-02)
        if eap is not None:
            n_values = len(eap['values'].split())
            assert n_values in (int(eap['count']), 2 * int(eap['count'])), (name, swath, pol, n_values)
            eap['form'] = 'iq' if n_values == 2 * int(eap['count']) else 'real'
        assert pol not in out.get(swath, {}), (name, swath, pol)
        out.setdefault(swath, {})[pol] = dict(
            elevationAntennaPattern=eap,
            azimuthAntennaPattern=pattern(p.find('azimuthAntennaPattern'), 'azimuthAngleIncrement'),
            azimuthAntennaElementPattern=pattern(p.find('azimuthAntennaElementPattern'), 'azimuthAngleIncrement'),
            absoluteCalibrationConstant=text(p.find('absoluteCalibrationConstant')),
            noiseCalibrationFactor=text(p.find('noiseCalibrationFactor')))
    return out


PATTERNS = ('elevationAntennaPattern', 'azimuthAntennaPattern', 'azimuthAntennaElementPattern')


def key(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()[:16]


def when(t):
    """An API time as an ISO string without zone ('Z' dropped: every time is UTC), comparable as text."""
    return datetime.datetime.fromisoformat(t.replace('Z', '+00:00')).replace(tzinfo=None).isoformat()


def intervals(products, patterns):
    def pick(unit, t):
        c = [p for p in products if p['unit'] == unit and p['validity_start'] <= t < p['validity_stop']]
        return max(c, key=lambda p: p['generation']) if c else None

    out = {}
    for unit in sorted({p['unit'] for p in products}):
        rows = []
        for t in sorted({p['validity_start'] for p in products if p['unit'] == unit}):
            cal = pick(unit, t)
            if cal is None:
                continue
            keys = {}
            for swath, pols in sorted(cal['values'].items()):
                for pol, v in sorted(pols.items()):
                    row = {}
                    for name in PATTERNS:
                        if v[name] is None:
                            row[name] = None
                            continue
                        k = key(v[name])
                        patterns[k] = v[name]
                        row[name] = k
                    row['absoluteCalibrationConstant'] = v['absoluteCalibrationConstant']
                    row['noiseCalibrationFactor'] = v['noiseCalibrationFactor']
                    keys.setdefault(swath, {})[pol] = row
            if rows and rows[-1]['params'] == keys:
                continue
            rows.append(dict(start=t, aux_cal=cal['product_name'], params=keys))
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
        products.append(dict(unit=row['product_name'][:3], product_name=row['product_name'],
                             validity_start=when(row['validity_start']), validity_stop=when(row['validity_stop']),
                             generation=re.search(r'_G(\d{8}T\d{6})', row['product_name']).group(1), md5=md5,
                             values=cal_values(document(path), row['product_name'])))
    patterns = {}
    units = intervals(products, patterns)
    years = sorted({p['validity_start'][:4] for p in products} | {p['generation'][:4] for p in products})
    table = dict(notice=f'Contains modified Copernicus Sentinel data {years[0]}-{years[-1]}',
                 licence='https://cds.climate.copernicus.eu/licences/ec-sentinel',
                 source='https://sar-mpc.eu/api/v1/', fetched=datetime.date.today().isoformat(),
                 rule='newest generation among the products with validity_start <= t < validity_stop',
                 products=len(products), swaths=list(SWATHS), units=units, patterns=dict(sorted(patterns.items())),
                 checksums={p['product_name']: p['md5'] for p in products})
    with open(os.path.join(outdir, 's1cal.json'), 'w') as f:
        json.dump(table, f, indent=1)
        f.write('\n')
    print(table['products'], {u: len(r) for u, r in units.items()}, len(patterns), 'patterns ->',
          os.path.join(outdir, 's1cal.json'))


if __name__ == '__main__':
    main()

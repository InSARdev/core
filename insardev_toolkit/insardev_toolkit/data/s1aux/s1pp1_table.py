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
Writes s1pp1.json of this folder: the Sentinel-1 SLC processing gains of the TOPS swaths (IW1-IW3, EW1-EW5), from every AUX_PP1
product of the SAR Mission Performance Cluster archive (https://sar-mpc.eu/api/v1/).

1. Lists AUX_PP1 through the public JSON API (pages followed by 'next') and downloads each product zip into the download
   folder (kept files are reused); each zip's MD5 is checked against the listing's 'hash'.
2. Reads each zip's data/s1?-aux-pp1.xml: the products IW_SLC__1 (swaths IW1-IW3) and EW_SLC__1 (EW1-EW5), per swath the
   slcProcParams/swathParamsList/swathParams `gain` (count 4, the polarisations HH HV VV VH in this order: the procGain of
   the azimuth processing, DI-MPC-IPFDPM 6.3.4.1.2 step 10), keeping the source's decimal strings.
3. Per unit, the applicable product at time t is the newest generation (the G time of the name) among the products with
   validity_start <= t < validity_stop (the API's times compared as datetimes: some carry a 'Z', some not), the rule of
   s1cal_table.py; at every validity start the applicable product is taken, and a row starts where the applicable product
   changes: start, stop (the next row's start, or the product's validity_stop for the last row), the product's name and
   generation, and per swath and polarisation its gain.
Usage: python3.13 -I s1pp1_table.py <download folder> [outdir]   (outdir defaults to this folder)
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

API = 'https://sar-mpc.eu/api/v1/?product_type=AUX_PP1'
FIELDS = ('product_name', 'physical_name', 'validity_start', 'validity_stop', 'creation_date', 'hash', 'size',
          'remote_url')
# the SLC product of each TOPS mode and its swaths; the order of the polarisations in a gain (AUX_PP1 slcSwathParamsType)
PRODUCTS = {'IW_SLC__1': ('IW1', 'IW2', 'IW3'), 'EW_SLC__1': ('EW1', 'EW2', 'EW3', 'EW4', 'EW5')}
SWATHS = tuple(s for swaths in PRODUCTS.values() for s in swaths)
POLARISATIONS = ('HH', 'HV', 'VV', 'VH')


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
        names = [n for n in z.namelist() if re.search(r'/data/s1[a-z]-aux-pp1\.xml$', n)]
        assert len(names) == 1, (path, names)
        return ET.fromstring(z.read(names[0]))


def text(e):
    return None if e is None or e.text is None else ' '.join(e.text.split())


def gains(root, name):
    """{swath: {polarisation: gain (the source's decimal string)}} of the TOPS SLC products of one AUX_PP1 product."""
    out = {}
    for product in root.iter('product'):
        pid = text(product.find('productId'))
        if pid not in PRODUCTS:
            continue
        for p in product.findall('slcProcParams/swathParamsList/swathParams'):
            swath = text(p.find('swath'))
            assert swath in PRODUCTS[pid], (name, pid, swath)
            assert swath not in out, (name, pid, swath)
            g = p.find('gain')
            values = text(g).split()
            if g.get('count') is None and len(values) == 1:
                # one gain without a count (the S1A products generated in 2014, of the schema before the per-polarisation gains;
                # none of them is applicable): the gain of every polarisation
                values = values * len(POLARISATIONS)
            assert len(values) == len(POLARISATIONS) and g.get('count') in (None, str(len(POLARISATIONS))), (name, pid, swath, values)
            out[swath] = dict(zip(POLARISATIONS, values))
    return out


def when(t):
    """An API time as an ISO string without zone ('Z' dropped: every time is UTC), comparable as text."""
    return datetime.datetime.fromisoformat(t.replace('Z', '+00:00')).replace(tzinfo=None).isoformat()


def intervals(products):
    def pick(unit, t):
        c = [p for p in products if p['unit'] == unit and p['validity_start'] <= t < p['validity_stop']]
        return max(c, key=lambda p: p['generation']) if c else None

    out = {}
    for unit in sorted({p['unit'] for p in products}):
        rows = []
        for t in sorted({p['validity_start'] for p in products if p['unit'] == unit}):
            pp1 = pick(unit, t)
            if pp1 is None or (rows and rows[-1]['aux_pp1'] == pp1['product_name']):
                continue
            if rows:
                rows[-1]['stop'] = t
            rows.append(dict(start=t, stop=pp1['validity_stop'], aux_pp1=pp1['product_name'], generation=pp1['generation'],
                             gains=pp1['gains']))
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
                             gains=gains(document(path), row['product_name'])))
    units = intervals(products)
    years = sorted({p['validity_start'][:4] for p in products} | {p['generation'][:4] for p in products})
    table = dict(notice=f'Contains modified Copernicus Sentinel data {years[0]}-{years[-1]}',
                 licence='https://cds.climate.copernicus.eu/licences/ec-sentinel',
                 source='https://sar-mpc.eu/api/v1/', fetched=datetime.date.today().isoformat(),
                 rule='newest generation among the products with validity_start <= t < validity_stop',
                 products=len(products), swaths=list(SWATHS), polarisations=list(POLARISATIONS), units=units,
                 checksums={p['product_name']: p['md5'] for p in products})
    with open(os.path.join(outdir, 's1pp1.json'), 'w') as f:
        json.dump(table, f, indent=1)
        f.write('\n')
    print(table['products'], {u: len(r) for u, r in units.items()}, '->', os.path.join(outdir, 's1pp1.json'))


if __name__ == '__main__':
    main()

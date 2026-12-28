#!/usr/bin/env python
# ----------------------------------------------------------------------------
# insardev_toolkit
#
# This file is part of the InSARdev project: https://github.com/AlexeyPechnikov/InSARdev
#
# Copyright (c) 2025, Alexey Pechnikov
#
# See the LICENSE file in the insardev_toolkit directory for license terms.
# ----------------------------------------------------------------------------
from setuptools import setup
import urllib.request

def get_version():
    with open("insardev_toolkit/__init__.py", "r") as f:
        for line in f:
            if line.startswith("__version__"):
                version = line.split('=')[1]
                version = version.replace("'", "").replace('"', "").strip()
                return version

# read the contents of local README file
from pathlib import Path
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text()

#upstream_url = 'https://raw.githubusercontent.com/AlexeyPechnikov/InSARdev/refs/heads/main/README.md'
#response = urllib.request.urlopen(upstream_url)
#long_description = response.read().decode('utf-8')

setup(
    name='insardev_toolkit',
    version=get_version(),
    description='InSAR.dev (Python InSAR): Geospatial Processing Toolkit',
    long_description=long_description,
    long_description_content_type='text/markdown',
    url='https://github.com/InSARdev/core',
    author='Alexey Pechnikov',
    author_email='alexey@pechnikov.dev',
    license='BSD-3-Clause',
    # data folders (documentation and inputs of the tables and grids, not imported): data/geoid, data/mapping, data/s1aux
    packages=['insardev_toolkit', 'insardev_toolkit.data.geoid', 'insardev_toolkit.data.mapping',
              'insardev_toolkit.data.s1aux'],
    include_package_data=True,
    package_data={'insardev_toolkit.data.geoid': ['*.nc', 'README.md', 'LICENSE', 'egm2008_2.5min.py',
                                                  'egm96_7.5min.py'],
                  'insardev_toolkit.data.mapping': ['*.txt', 'README.md', 'LICENSE', 'mapping_tables.py'],
                  'insardev_toolkit.data.s1aux': ['s1aux.json', 's1cal.json', 'README.md', 'LICENSE', 's1aux_table.py',
                                                 's1cal_table.py', 's1pp1.json', 's1pp1_table.py']},
    install_requires=['xarray>=2024.1.0',
                      'numpy',
                      'numba',
                      'llvmlite',
                      'ncompress',
                      'pandas>=2.2',
                      'geopandas',
                      'distributed>=2024.1.0',
                      'dask[complete]>=2024.4.1',
                      'joblib',
                      'psutil',
                      'tqdm',
                      'ipywidgets',
                      'shapely>=2.0.2',
                      'xmltodict',
                      'rioxarray',
                      'rasterio',
                      'tifffile',
                      'remotezip',
                      'matplotlib',
                      'h5py',
                      'h5netcdf',
                      'hdf5plugin>=4.1.0',
                      'imagecodecs',
                      'requests',
                      'scipy',
                      'pyproj',
                      'affine',
                      'numcodecs',
                      'urllib3',
                      'tornado',
                      'fsspec',
                      'aiohttp',
                      'ipython'
                      ],
    extras_require={
                      'vtk_support': ['vtk', 'panel', 'pyvista', 'trame']
    },
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Science/Research',
        'Natural Language :: English',
        'Operating System :: OS Independent',
        'Programming Language :: Python',
        'Programming Language :: Python :: 3.12',
        'Programming Language :: Python :: 3.13'
    ],
    python_requires='>=3.12',
    keywords='satellite interferometry, SAR, InSAR, remote sensing, ALOS-1, ALOS-2, ENVISAT, ERS-1, ERS-2, NISAR, Sentinel-1, geospatial analysis, DEM, topography, SRTM, Copernicus, OpenStreetMap, OSM, Google Maps, ASF, ESA, CDSE, ERA5, VMF3, IONEX, NetCDF, GeoTIFF, VTK'
)

#!/usr/bin/env python
# ----------------------------------------------------------------------------
# insardev
#
# This file is part of the InSARdev project: https://github.com/AlexeyPechnikov/InSARdev
#
# Copyright (c) 2025, Alexey Pechnikov
#
# See the LICENSE file in the insardev directory for license terms.
# Professional use requires an active per-seat subscription at: https://patreon.com/pechnikov
# ----------------------------------------------------------------------------
from setuptools import setup
import urllib.request

def get_version():
    with open("insardev/__init__.py", "r") as f:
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
    name='insardev',
    version=get_version(),
    description='InSAR.dev (Python InSAR): Satellite Interferometry Framework',
    long_description=long_description,
    long_description_content_type='text/markdown',
    url='https://github.com/AlexeyPechnikov/InSARdev',
    author='Alexey Pechnikov',
    author_email='alexey@pechnikov.dev',
    license='InSAR.dev Source-Available License',
    license_files=['LICENSE'],
    packages=['insardev'],
    include_package_data=True,
    install_requires=['insardev_toolkit>=2026.12.3',
                      'xarray',
                      'bottleneck',
                      'numpy',
                      'ortools',
                      'pandas',
                      'geopandas',
                      'shapely',
                      'rasterio',
                      'rioxarray',
                      'distributed',
                      'dask-geopandas',
                      'psutil',
                      'dask[complete]',
                      'zarr',
                      'tensorstore',
                      'numcodecs',
                      'numba',
                      'rocket-fft>=0.4.1',
                      'pyproj',
                      'scipy',
                      'statsmodels>=0.14.0',
                      'matplotlib',
                      'adjustText',
                      'fsspec',
                      'tqdm',
                      'joblib',
                      'opencv-python'
                      ],
    extras_require={
                      'vtk_support': ['vtk', 'panel']
    },
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Science/Research',
        'Natural Language :: English',
        'License :: Other/Proprietary License',
        'Operating System :: POSIX',
        'Operating System :: POSIX :: Linux',
        'Operating System :: MacOS',
        'Programming Language :: Python',
        'Programming Language :: Python :: 3.12',
        'Programming Language :: Python :: 3.13'
    ],
    python_requires='>=3.12',
    keywords='satellite interferometry, SAR, InSAR, remote sensing, ALOS-1, ALOS-2, ENVISAT, ERS-1, ERS-2, NISAR, Sentinel-1, SBAS, PSI, geospatial analysis'
)

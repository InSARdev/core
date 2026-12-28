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
CONAE: SAOCOM-1 products ordered in CONAE's catalogue, downloaded and stored in the InSARdev layout.

CONAE delivers SAOCOM scenes only to the user who ordered them in its catalogue (https://catalog.saocom.conae.gov.ar), on an
FTP server with a temporary read-only account, the same in all delivery emails of the user. CONAE(username,
password).search() lists the scenes delivered there, download() takes all or some of them, and CONAE().safeload() reads the
delivered files (utils_saocom).
"""
import os

# the smallest crop, the rounding of its lines (both as for the other stripmap missions, ASF.py) and the lines kept on each
# side of the bbox. A focused image needs no synthetic aperture around the bbox, only the azimuth sidelobes of its targets.
_MIN_CROP_PIXELS = 512
_LINE_BLOCK = 512
_LINE_MARGIN = 512
# the server of the deliveries, the seconds it may stay silent and the bytes of one read
_FTP_HOST = 'ftp01.uss.saocom.conae.gov.ar'
_TIMEOUT = 60
_BLOCK = 1 << 18
# the scenes downloaded or stored at the same time
_JOBS = 3


class _RemoteFile:
    """
    A file of the FTP server read in parts, over one connection that is opened again after an error.

    Examples
    --------
    >>> remote = _RemoteFile(CONAE(username, password), 'EOL1.../S1A_...zip', 2459811584, bar.update, 30, 3, threading.Event())
    >>> remote.read(0, 4)
    b'PK\\x03\\x04'
    """

    def __init__(self, conae, path, size, progress, retries, timeout_second, stop):
        from .HTTP import attempts

        self.conae, self.path, self.size, self.progress = conae, path, size, progress
        self.limit, self.timeout_second, self.stop, self.ftp = attempts(retries), timeout_second, stop, None

    def close(self):
        """Close the connection.

        Examples
        --------
        >>> remote.close()
        """
        if self.ftp is not None:
            self.ftp.close()
            self.ftp = None

    def blocks(self, start, end):
        """
        Iterate over the bytes from start to end as they arrive; an interrupted transfer continues from its last byte.

        Examples
        --------
        >>> for block in remote.blocks(0, 1 << 20): print(len(block))
        """
        import ftplib

        empty = 0
        while start < end:
            before, error, data = start, None, None
            try:
                self.ftp = self.ftp or self.conae._connect()
                data = self.ftp.transfercmd(f'RETR {self.path}', rest=start or None)
                while start < end:
                    block = data.recv(min(_BLOCK, end - start))
                    if not block:
                        raise EOFError(f'the server ended the file at byte {start}')
                    start += len(block)
                    self.progress(len(block))
                    yield block
            except (InterruptedError, PermissionError):
                raise
            except (OSError, EOFError, ftplib.Error) as e:
                error = e
            finally:
                if data is not None:
                    data.close()
                if error is not None:
                    self.close()
                elif self.ftp is not None:
                    # the answer to the end of the transfer: a refusal when the rest of the file was not taken
                    try:
                        self.ftp.voidresp()
                    except ftplib.error_reply:
                        pass
                    except (ftplib.Error, OSError, EOFError):
                        self.close()
            if error is not None:
                empty = 0 if start > before else empty + 1
                if empty >= self.limit:
                    raise IOError(f'{self.path}: {empty} attempts without a byte: {error}')
                if self.stop.wait(self.timeout_second):
                    raise InterruptedError('stopped')

    def read(self, start, end):
        """
        The bytes from start to end.

        Examples
        --------
        >>> remote.read(0, 4)
        """
        end = min(end, self.size)
        self.progress(0, end - start)
        return b''.join(self.blocks(start, end))

    def member(self, reader, member):
        """
        The blocks function (utils_saocom.CropImage) of a member of the ZIP: its deflated bytes. reader is the open file.

        Examples
        --------
        >>> next(remote.member(reader, members['HH'])(0, 1024))
        """
        import struct

        reader.seek(member.header_offset + 26)
        start = member.header_offset + 30 + sum(struct.unpack('<HH', reader.read(4)))
        return lambda first, end: self.blocks(start + first, start + end)


class CONAE:
    """
    SAOCOM-1 scenes of CONAE, the Argentine space agency.

    The username and password are the temporary FTP access of CONAE's delivery emails; the login of CONAE's catalogue is
    not used and does not work there.

    Examples
    --------
    >>> from insardev_toolkit import CONAE
    >>> conae = CONAE(username, password)
    >>> scenes = conae.search()
    >>> conae.download('saocom_products/', scenes)
    >>> conae.safeload('saocom_products/', 'data/', bbox=(-69.65, -35.18, -69.40, -35.00))
    """

    # the table of the stored scenes
    _COLUMNS = ['scene', 'status', 'path', 'row', 'beam', 'date', 'polarizations', 'orbit', 'target_dir']

    def __init__(self, username=None, password=None):
        """
        Keep the FTP account of the deliveries; no network call is made.

        Parameters
        ----------
        username : str, optional
            The FTP user of CONAE's delivery emails ('Usuario', 'User'). safeload needs none.
        password : str, optional
            The FTP password of the emails ('Contraseña', 'Password').

        Examples
        --------
        >>> CONAE(username=None, password=None)
        """
        self.username = username
        self.password = password

    def search(self, n_jobs=6, retries=30, timeout_second=3):
        """
        List the scenes delivered to the account: all that are on the FTP server now.

        The server holds the ordered scenes only, each until its delivery expires. The fields come from the side file
        (``.xemt``) of every product.

        Parameters
        ----------
        n_jobs : int, optional
            The connections to the server. Default 6.
        retries : int, optional
            The attempts to read a scene before the search fails. Default 30.
        timeout_second : float, optional
            The seconds between the attempts. Default 3.

        Returns
        -------
        geopandas.GeoDataFrame
            One row per product, sorted by startTime, CRS EPSG:4326: sceneName (the product ID, which download takes),
            platform, pathNumber, frameNumber (the whole part of CONAE's row), beamMode, polarization, flightDirection, startTime,
            stopTime, processingLevel, orbit (OL, OLF or OLVF, the most precise first), productionTime, size (the bytes of the files)
            and geometry (the footprint). One acquisition processed more than once has a row for every product. A product
            whose files are not both on the server is not listed, with a WARNING.

        Raises
        ------
        PermissionError
            The server refuses the account: the credentials are wrong or expired.

        Examples
        --------
        >>> scenes = CONAE(username, password).search()
        >>> scenes[scenes.startTime >= '2024-01-01']
        """
        import geopandas as gpd

        columns = ['sceneName', 'platform', 'pathNumber', 'frameNumber', 'beamMode', 'polarization', 'flightDirection',
                   'startTime', 'stopTime', 'processingLevel', 'orbit', 'productionTime', 'size', 'geometry']
        with self._connect() as ftp:
            names = [name for name in ftp.nlst() if self._is_scene(name)]
        rows = []
        for scene, (files, xemt) in self._folders(names, n_jobs, retries, timeout_second, xemt=True).items():
            if not self._complete(files):
                print(f'WARNING: {scene} is not listed: its .zip and .xemt are not both on the server')
                continue
            rows.append(self._row(scene, files, xemt.decode('utf-8')))
        found = gpd.GeoDataFrame(rows, columns=columns, geometry='geometry', crs='EPSG:4326')
        return found.sort_values(['startTime', 'productionTime'], ignore_index=True)

    def download(self, basedir, scenes, polarization=None, bbox=None, n_jobs=_JOBS, skip_exist=True, retries=30, timeout_second=3):
        """
        Download delivered SAOCOM-1 products from CONAE's FTP server, whole or only the part of a bbox.

        Without ``bbox`` and ``polarization`` the products are stored as they are delivered, for safeload:
        ``basedir/<product ID>/<name>.zip`` and ``.xemt``. A file appears under its name when it is complete; until then it
        is ``<name>.tmp``, which the next call continues.

        With one of them ``basedir`` gets the files that safeload writes, and no product is stored: the images are read
        from the products on the server, and of each only the shorter way to the lines of the bbox, from its start or from
        its end (utils_saocom.CropImage). An interrupted image starts again with the next call. Of an acquisition
        processed more than once one product is read, as safeload chooses it.

        Parameters
        ----------
        basedir : str
            The folder of the products or, with ``bbox`` or ``polarization``, of the stored scenes. Created if missing.
        scenes : str, list or geopandas.GeoDataFrame
            The rows of search, all or a selection, or their sceneName values ('EOL1ASARSAO1A825327'): one name, a list or
            a newline-separated string of them.
        polarization : None, str or list, optional
            The polarizations to store ('HH', ['HH', 'HV']); one that a product lacks gets a WARNING. None (default): all.
        bbox : tuple of float, optional
            (west, south, east, north) in WGS84 degrees, at least 20 x 20 km: the crop of safeload. None (default): the
            whole images.
        n_jobs : int, optional
            The files, or with ``bbox`` or ``polarization`` the scenes, downloaded at the same time. Default 3.
        skip_exist : bool, optional
            Skip the products that are complete in ``basedir``, without a request to the server. Default True.
        retries : int, optional
            The attempts in a row without a byte before a file fails. Default 30.
        timeout_second : float, optional
            The seconds between the attempts. Default 3.

        Returns
        -------
        pandas.DataFrame
            One row per product: ``[scene, status, size, target_dir]``. ``status`` is 'downloaded' or 'skipped', ``size``
            the bytes of its files. With ``bbox`` or ``polarization``: the table of safeload.

        Raises
        ------
        PermissionError
            The server refuses the account: the credentials are wrong or expired.
        RuntimeError
            For the products that are not complete, after all the others are downloaded.

        Examples
        --------
        >>> conae = CONAE(username, password)
        >>> scenes = conae.search()
        >>> conae.download('saocom_products/', scenes)
        >>> conae.download('saocom_products/', scenes[scenes.pathNumber == 152])
        >>> conae.download('saocom_products/', 'EOL1ASARSAO1A15876193')
        >>> conae.download('data/', scenes, polarization='HH', bbox=(-69.65, -35.18, -69.40, -35.00))
        """
        import queue
        import shutil
        import threading
        from concurrent.futures import ThreadPoolExecutor
        import pandas as pd
        from tqdm.auto import tqdm
        from .ASF import ASF
        from .utils_files import exists

        if isinstance(scenes, pd.DataFrame):
            scenes = scenes['sceneName'].tolist()
        elif isinstance(scenes, str):
            scenes = scenes.split('\n')
        scenes = list(dict.fromkeys(scene.strip() for scene in scenes if scene.strip()))
        if not scenes:
            raise ValueError('no scenes to download')
        unknown = [scene for scene in scenes if not self._is_scene(scene)]
        if unknown:
            raise ValueError(f"not SAOCOM product IDs (EOL1..): {', '.join(unknown)}")

        if polarization is not None or bbox is not None:
            if bbox is not None:
                bbox = ASF._nisar_check_bbox(bbox, mission='SAOCOM')
            return self._crops(basedir, scenes, polarization, bbox, n_jobs, skip_exist, retries, timeout_second)

        records, missing, tasks, failed = {}, [], [], {}
        for scene in scenes:
            folder = os.path.join(basedir, scene)
            records[scene] = dict(scene=scene, status='skipped', size=0, target_dir=folder)
            names = os.listdir(folder) if skip_exist and os.path.isdir(folder) else []
            held = {n: os.path.getsize(os.path.join(folder, n)) for n in names
                    if n.endswith(('.zip', '.xemt')) and exists(os.path.join(folder, n))}
            if self._complete(held):
                records[scene]['size'] = sum(held.values())
            else:
                missing.append(scene)
        for scene, (files, _) in self._folders(missing, n_jobs, retries, timeout_second).items():
            if not self._complete(files):
                failed[scene] = 'its files are not on the server: the delivery is not published yet or has expired'
                continue
            folder = records[scene]['target_dir']
            records[scene].update(status='downloaded', size=sum(files.values()))
            os.makedirs(folder, exist_ok=True)
            tasks += [(scene, f'{scene}/{name}', size, os.path.join(folder, name)) for name, size in sorted(files.items())]

        def kept(target, size):
            """The bytes of a file that are here already; a temporary file that is not its start is removed.

            Examples
            --------
            >>> kept('saocom_products/EOL1ASARSAO1A15876193/S1A_...zip', 3247204772)
            """
            if skip_exist and os.path.exists(target) and os.path.getsize(target) == size:
                return size
            tmp = target + '.tmp'
            if os.path.exists(tmp) and (not skip_exist or os.path.getsize(tmp) > size):
                os.remove(tmp)
            return os.path.getsize(tmp) if os.path.exists(tmp) else 0

        held = [kept(target, size) for *_, size, target in tasks]
        total = sum(task[2] for task in tasks)
        if tasks and total - sum(held) > shutil.disk_usage(basedir).free:
            raise OSError(f'{basedir}: {(total - sum(held)) / 1e9:.1f} GB to download, '
                          f'{shutil.disk_usage(basedir).free / 1e9:.1f} GB free')
        n_jobs = max(1, min(int(n_jobs), len(tasks) or 1))
        stop, lock, rows = threading.Event(), threading.Lock(), queue.SimpleQueue()
        for row in range(1, n_jobs + 1):
            rows.put(row)
        style = dict(unit='B', unit_scale=True, unit_divisor=1024)

        def job(task, have, whole):
            """Downloads one file, with a bar of its own in a free row under the bar of all files.

            Examples
            --------
            >>> job(tasks[0], 0, whole)
            """
            scene, path, size, target = task
            if have == size and os.path.exists(target):
                return
            row = rows.get()
            try:
                with tqdm(total=size, initial=have, desc=f'{scene}{os.path.splitext(target)[1]}', position=row, leave=False,
                          **style) as bar:
                    def progress(n):
                        """Adds n bytes to both bars; ends the download when the call was interrupted.

                        Examples
                        --------
                        >>> progress(1024)
                        """
                        if stop.is_set():
                            raise InterruptedError('stopped')
                        with lock:
                            bar.update(n)
                            whole.update(n)
                    self._fetch(path, size, target, progress, retries, timeout_second, stop)
            except Exception as e:
                failed[scene] = f'{os.path.basename(target)}: {e}'
            finally:
                rows.put(row)

        if tasks:
            with tqdm(total=total, initial=sum(held), desc='Downloading SAOCOM'.ljust(25), **style) as whole, \
                 ThreadPoolExecutor(n_jobs) as pool:
                try:
                    for future in [pool.submit(job, task, have, whole) for task, have in zip(tasks, held)]:
                        future.result()
                except BaseException:
                    stop.set()
                    pool.shutdown(cancel_futures=True)
                    raise
        if failed:
            raise RuntimeError(f'{len(failed)} of {len(scenes)} products are not complete, call again to continue: '
                               + '; '.join(f'{scene}: {error}' for scene, error in failed.items()))
        return pd.DataFrame.from_records(list(records.values()), columns=['scene', 'status', 'size', 'target_dir'])

    def _crops(self, datadir, scenes, polarization, bbox, n_jobs, skip_exist, retries, timeout_second):
        """
        Store the scenes of the server in the layout of safeload, the images read over the network: its table.

        Examples
        --------
        >>> CONAE(username, password)._crops('data', ['EOL1ASARSAO1A15876193'], 'HH', bbox, 1, True, 30, 3)
        """
        import threading
        import zipfile
        import zlib
        from concurrent.futures import ThreadPoolExecutor
        import pandas as pd
        from tqdm.auto import tqdm
        from . import utils_saocom

        if polarization is not None:
            polarization = [p.upper() for p in ([polarization] if isinstance(polarization, str) else polarization)]
            wrong = [p for p in polarization if p not in ('HH', 'HV', 'VH', 'VV')]
            if wrong or not polarization:
                raise ValueError(f'polarization {wrong or polarization}: use HH, HV, VH or VV')
        os.makedirs(datadir, exist_ok=True)
        products, records, failed = [], [], {}
        for scene, (files, xemt) in self._folders(scenes, n_jobs, retries, timeout_second, xemt=True).items():
            if not self._complete(files):
                failed[scene] = 'its files are not on the server: the delivery is not published yet or has expired'
                continue
            name = next(n for n in files if n.endswith('.zip'))
            try:
                product = utils_saocom.parse_xemt(xemt.decode('utf-8'), os.path.splitext(name)[0])
            except ValueError as e:
                failed[scene] = str(e)
                continue
            products.append(dict(product, zip=f'{scene}/{name}', size=files[name], xemt=xemt))

        chosen = self._chosen(products, records)
        stop, lock = threading.Event(), threading.Lock()

        def job(product, bar):
            """Store one scene: its row, or None when it failed.

            Examples
            --------
            >>> job(products[0], bar)
            """
            def progress(n, planned=0):
                """Adds read and planned bytes to the bar; ends the download when the call was interrupted.

                Examples
                --------
                >>> progress(1024)
                """
                if stop.is_set():
                    raise InterruptedError('stopped')
                with lock:
                    bar.total += planned
                    bar.update(n)

            stored = self._stored(product, datadir, polarization) if skip_exist else None
            if stored is not None:
                return stored
            remote = _RemoteFile(self, product['zip'], product['size'], progress, retries, timeout_second, stop)
            try:
                self._check(product, bbox)
                return self._store(product, datadir, bbox, skip_exist, polarization, remote)
            except utils_saocom.SmallCropError as e:
                print(f"WARNING: {product['id']} is not stored: {e}.")
                return self._record(product, 'outside bbox')
            except (ValueError, OSError, EOFError, zipfile.BadZipFile, zlib.error) as e:
                failed[product['id']] = str(e)
            finally:
                remote.close()

        if chosen:
            with tqdm(total=0, desc='Downloading SAOCOM'.ljust(25), unit='B', unit_scale=True, unit_divisor=1024) as bar, \
                 ThreadPoolExecutor(max(1, min(int(n_jobs), len(chosen)))) as pool:
                try:
                    records += [r for r in [f.result() for f in [pool.submit(job, p, bar) for p in chosen]] if r]
                except BaseException:
                    stop.set()
                    pool.shutdown(cancel_futures=True)
                    raise
            self._remove_empty(chosen, datadir)
        if failed:
            raise RuntimeError(f'{len(failed)} of {len(scenes)} products are not stored, call again for them: '
                               + '; '.join(f'{scene}: {error}' for scene, error in failed.items()))
        return pd.DataFrame.from_records(records, columns=self._COLUMNS)

    @classmethod
    def _remove_empty(cls, products, datadir):
        """
        Remove the folders of the products in datadir that hold nothing. Scenes of several dates share one folder, so it is
        called when no scene is being stored.

        Parameters
        ----------
        products : list of dict
            The products (utils_saocom.parse_xemt).
        datadir : str
            The folder of the stored scenes.

        Examples
        --------
        >>> CONAE._remove_empty(products, 'data')
        """
        for folder in {cls._targets(product, datadir, ())[0] for product in products}:
            if os.path.isdir(folder) and not os.listdir(folder):
                os.rmdir(folder)

    @staticmethod
    def _is_scene(name):
        """
        Whether a name is a product ID, which is also the name of the product's folder on the server.

        Examples
        --------
        >>> CONAE._is_scene('EOL1ASARSAO1A15876193')
        True
        """
        import re

        return re.fullmatch(r'EOL1[A-Z0-9]+', name) is not None

    @staticmethod
    def _complete(files):
        """
        Whether the files {name: size} of a folder are a product: a .zip and the .xemt of the same name.

        Examples
        --------
        >>> CONAE._complete({'S1A_1.zip': 10, 'S1A_1.xemt': 1})
        True
        """
        stems = [{os.path.splitext(n)[0] for n in files if n.endswith(extension)} for extension in ('.zip', '.xemt')]
        return bool(stems[0] & stems[1])

    @staticmethod
    def _row(scene, files, text):
        """
        The row of search for a product: its files {name: size} and the text of its side file. A field that the side file
        does not hold is None.

        Examples
        --------
        >>> CONAE._row('EOL1ASARSAO1A15876193', files, open('S1A_...xemt').read())
        """
        import re
        from shapely.geometry import Polygon

        def field(tag, within=''):
            """The text of the first element of a name.

            Examples
            --------
            >>> field('beamID')
            """
            found = re.search(rf'{within}<{tag}>\s*([^<]+?)\s*</{tag}>', text)
            return found[1] if found else None

        frame = re.search(r'<frame>(.*?)</frame>', text, re.S)
        corners = re.findall(r'<lat>\s*([^<\s]+)\s*</lat>\s*<lon>\s*([^<\s]+)', frame[1] if frame else '')
        path, row, polarization = field('Path'), field('Row'), field('acquiredPols')
        orbit = re.search(r'_L1[A-D]_([A-Z]+)_', next(iter(files)))
        return {'sceneName': scene, 'platform': field('platform'), 'pathNumber': int(path) if path else None,
                'frameNumber': int(float(row)) if row else None, 'beamMode': field('beamID'),
                'polarization': polarization.replace('-', '+') if polarization else None,
                'flightDirection': field('OrbitDirection'), 'startTime': field('startTime', r'<timePeriod>\s*'),
                'stopTime': field('endTime'), 'processingLevel': field('procLevel'), 'orbit': orbit[1] if orbit else None,
                'productionTime': field('productionTime'), 'size': sum(files.values()),
                'geometry': Polygon([(float(lon), float(lat)) for lat, lon in corners]) if len(corners) > 2 else None}

    def _connect(self):
        """
        A connection to the FTP server, in binary mode.

        Examples
        --------
        >>> with CONAE(username, password)._connect() as ftp: ftp.nlst()
        """
        import ftplib

        if not self.username or not self.password:
            raise ValueError("CONAE(username, password): the FTP account of CONAE's delivery emails is needed")
        ftp = ftplib.FTP(_FTP_HOST, timeout=_TIMEOUT)
        try:
            ftp.login(self.username, self.password)
            ftp.voidcmd('TYPE I')
        except ftplib.error_perm as e:
            ftp.close()
            raise PermissionError(f'CONAE refused the FTP account: {str(e).rstrip('.')}. It is temporary: order the products again for a '
                                  'new one') from None
        except BaseException:
            ftp.close()
            raise
        return ftp

    def _folders(self, scenes, n_jobs, retries, timeout_second, xemt=False):
        """
        The folders of the scenes on the server, in their order: {scene: ({file name: size}, the bytes of the .xemt or
        None)}; a scene that is not there has no files. Every connection reads one scene after another.

        Examples
        --------
        >>> CONAE(username, password)._folders(['EOL1ASARSAO1A15876193'], 1, 30, 3)
        """
        import ftplib
        import queue
        import threading
        from concurrent.futures import ThreadPoolExecutor
        from tqdm.auto import tqdm
        from .HTTP import attempts

        if not scenes:
            return {}
        found, todo, limit, stop = {}, queue.SimpleQueue(), attempts(retries), threading.Event()
        for scene in scenes:
            todo.put(scene)

        def read(ftp, scene):
            """One folder of the server.

            Examples
            --------
            >>> read(ftp, 'EOL1ASARSAO1A15876193')
            """
            lines, parts = [], []
            try:
                ftp.retrlines(f'LIST {scene}', lines.append)
            except ftplib.error_perm:
                return {}, None
            # -rw-rw-r-- 1 ftp ftp <size> <month> <day> <time> <name>
            entries = [line.split(None, 8) for line in lines if line.startswith('-')]
            files = {entry[8]: int(entry[4]) for entry in entries if entry[8].endswith(('.zip', '.xemt'))}
            side = next((name for name in files if name.endswith('.xemt')), None)
            if not xemt or side is None:
                return files, None
            ftp.retrbinary(f'RETR {scene}/{side}', parts.append)
            return files, b''.join(parts)

        def work(bar):
            """Reads scenes until none is left, over one connection, opened again after an error.

            Examples
            --------
            >>> work(bar)
            """
            ftp, tries = None, 0
            try:
                while not stop.is_set():
                    try:
                        scene = todo.get_nowait()
                    except queue.Empty:
                        return
                    while True:
                        try:
                            ftp = ftp or self._connect()
                            found[scene] = read(ftp, scene)
                            tries = 0
                            bar.update(1)
                            break
                        except PermissionError:
                            raise
                        except (OSError, EOFError, ftplib.Error) as e:
                            if ftp:
                                ftp.close()
                            ftp, tries = None, tries + 1
                            if tries >= limit:
                                raise IOError(f'{scene}: {tries} attempts to read its folder: {e}') from None
                            if stop.wait(timeout_second):
                                return
            except BaseException:
                stop.set()
                raise
            finally:
                if ftp:
                    ftp.close()

        n_jobs = max(1, min(int(n_jobs), len(scenes)))
        with tqdm(total=len(scenes), desc='Listing SAOCOM'.ljust(25), unit='scene') as bar, ThreadPoolExecutor(n_jobs) as pool:
            try:
                for future in [pool.submit(work, bar) for _ in range(n_jobs)]:
                    future.result()
            except BaseException:
                stop.set()
                raise
        return {scene: found[scene] for scene in scenes}

    def _fetch(self, path, size, target, progress, retries, timeout_second, stop):
        """
        One file of the server, continued from its temporary file; progress(bytes) is called for every read.

        Examples
        --------
        >>> CONAE(username, password)._fetch(path, 3247204772, 'S1A_...zip', bar.update, 30, 3, threading.Event())
        """
        import ftplib
        from .HTTP import attempts

        tmp, empty, limit = target + '.tmp', 0, attempts(retries)
        while True:
            have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
            error = None
            if have < size:
                try:
                    with open(tmp, 'ab') as f:
                        def write(block):
                            """Stores a block and reports it.

                            Examples
                            --------
                            >>> write(b'')
                            """
                            f.write(block)
                            progress(len(block))
                        with self._connect() as ftp:
                            ftp.retrbinary(f'RETR {path}', write, _BLOCK, rest=have or None)
                except (InterruptedError, PermissionError):
                    raise
                except (OSError, EOFError, ftplib.Error) as e:
                    error = e
            held = os.path.getsize(tmp) if os.path.exists(tmp) else 0
            # all bytes are here, whatever happened to the connection after the last one
            if held == size:
                os.replace(tmp, target)
                return
            if held > size:
                os.remove(tmp)
                raise IOError(f'{held} bytes received, the server announced {size}')
            empty = 0 if held > have else empty + 1
            if empty >= limit:
                raise IOError(f'{held} of {size} bytes, {empty} attempts without a byte: {error or "no error reported"}')
            stop.wait(timeout_second)
            if stop.is_set():
                raise InterruptedError('stopped')

    def safeload(self, saocomdir, datadir, scenes=None, bbox=None, skip_errors=False, skip_exist=True, n_jobs=None):
        """
        Store the downloaded SAOCOM-1 L1A stripmap products of a folder in the InSARdev layout, cropped to a bbox.

        A product is two files of one name, `S1?_OPER_SAR_EOSSP__CORE_L1A_....zip` and `.xemt`, in ``saocomdir`` or one of
        its subfolders. It is read as it is, without unpacking, and needs no network. Every polarization becomes one
        file, ``datadir/<path>_<row>_<beam>/SAO_<path>_<row>_<beam>_<date>_<polarization>.nc``, with the complex samples
        unchanged and the product's own annotations inside (utils_saocom): the products are not needed afterwards.

        CONAE can deliver one acquisition processed more than once, with orbits of different precision. One of them is
        stored: the most precise orbit (OL, then OLF, then OLVF in the file name), then the newest production.

        TOPSAR products are not supported.

        An address instead of the folder, such as the page of CONAE's test products, stores the products found there: a
        page is searched for links to ZIP files, and the files that hold a supported product are taken. A product whose
        geometry, known from its side file, does not reach the bbox is not downloaded. CONAE publishes a product ZIP packed
        in another ZIP, so it has to be downloaded whole: one at a time, into a temporary folder in ``datadir`` that is
        removed when the scene is stored.

        Parameters
        ----------
        saocomdir : str
            The folder of the downloaded products, or the https address of a page or of one ZIP file.
        datadir : str
            Target directory. Created if missing.
        scenes : str or list, optional
            The products to store, by product ID ('EOL1ASARSAO1A825327') or file name without extension; a single string,
            a newline-separated string or a list. None (default): every product of ``saocomdir``.
        bbox : tuple of float, optional
            (west, south, east, north) in WGS84 degrees, at least 20 km long on each side, as for the other missions; a
            smaller one raises before anything is read. Only the lines that the transform's grid of the bbox reaches at any
            height from -500 to 9000 m are stored, with a margin, and all range samples. A product that holds less than
            512 lines or range samples of the bbox is not stored. None (default): the whole image.
        skip_errors : bool, optional
            If False (default), raise on a product that cannot be stored (a missing or damaged file, an unsupported mode);
            the scenes being stored at that moment are completed first. If True, print a warning and continue with the next
            one. An empty file always raises.
        skip_exist : bool, optional
            Skip the scenes whose files all exist in ``datadir``, whatever their crop. Default True. False writes them
            again, as is needed for another bbox or for a product with a more precise orbit.
        n_jobs : int, optional
            The scenes of a folder stored at the same time, in threads: each holds one block of lines in memory. Negative
            values follow joblib: -1 all CPUs, -2 all but one, and so on; 0 raises ValueError. None (default): as many as
            download takes, 3. The products of an address are always stored one after another.

        Returns
        -------
        pandas.DataFrame
            One row per product: ``[scene, status, path, row, beam, date, polarizations, orbit, target_dir]``. ``status``
            is 'created', 'skipped', 'duplicate of <product ID>', 'outside bbox' or 'error: <reason>'.

        Examples
        --------
        >>> from insardev_toolkit import CONAE
        >>> # every product of the folder, whole
        >>> CONAE().safeload('saocom_products/', 'data/')
        >>> # one product, cropped
        >>> CONAE().safeload('saocom_products/', 'data/', 'EOL1ASARSAO1A825327', bbox=(-62.8, -33.4, -62.5, -33.1))
        >>> # the test products of CONAE's site
        >>> CONAE().safeload('https://catalogos.conae.gov.ar/catalogo/catalogoSatSaocomAdel_en.html', 'data/',
        ...                  bbox=(-62.8, -33.4, -62.5, -33.1))
        """
        import zipfile
        import zlib
        from concurrent.futures import ThreadPoolExecutor
        from functools import partial
        import pandas as pd
        from . import utils_saocom
        from .ASF import ASF
        from .HTTP import NotFound, joblib_jobs
        from .utils_files import EmptyFileError, exists

        records, products, n_jobs = [], [], joblib_jobs(_JOBS if n_jobs is None else n_jobs)

        def failed(scene, error, **fields):
            if not skip_errors or isinstance(error, EmptyFileError):
                raise error
            print(f'WARNING: {scene} is not stored: {error}')
            records.append({'scene': scene, 'status': f'error: {error}', **fields})

        if bbox is not None:
            bbox = ASF._nisar_check_bbox(bbox, mission='SAOCOM')
        os.makedirs(datadir, exist_ok=True)
        web = saocomdir.startswith(('https://', 'http://'))
        if web:
            products = self._published(saocomdir, scenes)
        for stem, files in {} if web else self._products(saocomdir, scenes).items():
            try:
                for extension in ('.xemt', '.zip'):
                    if extension not in files:
                        raise FileNotFoundError(f'{stem}{extension} is missing: a product is its .zip and its .xemt')
                    exists(files[extension])
                with open(files['.xemt'], 'rb') as f:
                    xemt = f.read()
                product = utils_saocom.parse_xemt(xemt.decode('utf-8'), stem)
            except (ValueError, OSError) as e:
                failed(stem, e)
                continue
            product.update(zip=files['.zip'], xemt=xemt)
            products.append(product)

        chosen = self._chosen(products, records)
        with ThreadPoolExecutor(max(1, min(n_jobs, len(chosen)))) as pool:
            try:
                # the scenes of a folder are stored in the pool, those of an address here; the rows and the messages follow
                # the order of the products
                stores = [partial(self._fetched, best, datadir, bbox, skip_exist) if web else
                          pool.submit(self._store, best, datadir, bbox, skip_exist).result for best in chosen]
                for best, store in zip(chosen, stores):
                    try:
                        records.append(store())
                    except utils_saocom.SmallCropError as e:
                        print(f"WARNING: {best['id']} is not stored: {e}.")
                        records.append(self._record(best, 'outside bbox'))
                    except (ValueError, OSError, zipfile.BadZipFile, zlib.error, NotFound) as e:
                        row = self._record(best, '')
                        failed(row.pop('scene'), e, **{k: v for k, v in row.items() if k != 'status'})
            finally:
                pool.shutdown(cancel_futures=True)
                self._remove_empty(chosen, datadir)
        return pd.DataFrame.from_records(records, columns=self._COLUMNS)

    @classmethod
    def _chosen(cls, products, records):
        """
        One product (utils_saocom.parse_xemt) of every acquisition: the most precise orbit, then the newest production. The
        others get their row in records.

        Examples
        --------
        >>> CONAE._chosen(products, records)
        """
        from .utils_saocom import ORBITS

        takes = {}
        for product in products:
            key = tuple(product[k] for k in ('satellite', 'acquisition', 'path', 'row', 'beam', 'date'))
            takes.setdefault(key, []).append(product)
        for take in takes.values():
            # stable sorts: the newest production, then the most precise orbit before it
            take.sort(key=lambda p: p['produced'], reverse=True)
            take.sort(key=lambda p: ORBITS.index(p['orbit']) if p['orbit'] in ORBITS else 99)
            best = take[0]
            for product in take[1:]:
                print(f"NOTE: {product['id']} is not stored: the acquisition of {best['id']} (orbit {product['orbit']}, "
                      f"stored {best['orbit']}).")
                records.append(cls._record(product, f"duplicate of {best['id']}"))
        return [take[0] for take in takes.values()]

    @staticmethod
    def _products(saocomdir, scenes=None):
        """
        The products of a folder and its subfolders of the first level: {file name without extension: {'.zip': path,
        '.xemt': path}}, those of ``scenes`` (safeload) in their order; an unknown one raises.

        Examples
        --------
        >>> CONAE._products('saocom_products/', ['EOL1ASARSAO1A825327'])
        """
        import re
        from glob import glob
        from .utils_saocom import is_product

        products = {}
        for path in sorted(glob(os.path.join(saocomdir, '*')) + glob(os.path.join(saocomdir, '*', '*'))):
            stem, extension = os.path.splitext(os.path.basename(path))
            if extension in ('.zip', '.xemt') and is_product(stem):
                products.setdefault(stem, {}).setdefault(extension, path)
        if not products:
            raise FileNotFoundError(f'no SAOCOM product (.zip and .xemt) in {saocomdir}')
        if scenes is None:
            return products
        if isinstance(scenes, str):
            scenes = list(filter(None, map(str.strip, scenes.split('\n'))))
        names = {stem: stem for stem in products}
        for stem, files in products.items():
            if '.xemt' in files:
                with open(files['.xemt'], encoding='utf-8') as f:
                    found = re.search(r'<id>\s*(\w+)', f.read())
                if found:
                    names[found[1]] = stem
        unknown = [scene for scene in scenes if scene not in names]
        if unknown:
            raise FileNotFoundError(f"no such SAOCOM product in {saocomdir}: {', '.join(unknown)}")
        return {names[scene]: products[names[scene]] for scene in scenes}

    @staticmethod
    def _record(product, status, polarizations=None, target_dir=None):
        """
        The row of safeload's table for a product (utils_saocom.parse_xemt).

        Examples
        --------
        >>> CONAE._record(product, 'created', ['HH', 'HV'], 'data/036_394_S6QP')
        """
        return {'scene': product['id'], 'status': status, **{k: product[k] for k in ('path', 'row', 'beam', 'date')},
                'polarizations': polarizations, 'orbit': product['orbit'], 'target_dir': target_dir}

    @staticmethod
    def _targets(product, datadir, polarizations):
        """
        The folder of a stored scene and its files {polarization: path}.

        Examples
        --------
        >>> CONAE._targets(product, 'data', ['HH', 'HV'])
        """
        frame = f"{product['path']:03d}_{product['row']:03d}_{product['beam']}"
        folder = os.path.join(datadir, frame)
        return folder, {p: os.path.join(folder, f"SAO_{frame}_{product['date']}_{p}.nc") for p in polarizations}

    @staticmethod
    def _check(product, bbox):
        """
        Raise utils_saocom.SmallCropError when a product holds too little of the bbox, from its side file alone: before
        anything of its ZIP is read.

        Examples
        --------
        >>> CONAE._check(product, (-62.8, -33.4, -62.5, -33.1))
        """
        from .utils_saocom import bbox_layers, check_extent, parse_raster

        if bbox is not None:
            raster = parse_raster(product['xemt'].decode('utf-8'))
            check_extent(bbox_layers(raster, bbox), (0, raster['lines'], 0, raster['pixels']), _MIN_CROP_PIXELS)

    @classmethod
    def _stored(cls, product, datadir, polarization=None):
        """
        The row of a scene that is complete in datadir, or None. The side file names its polarizations, so nothing of the
        product's ZIP is needed.

        Examples
        --------
        >>> CONAE._stored(product, 'data', ['HH'])
        """
        import re
        from .utils_files import exists

        found = re.search(rb'<acquiredPols>\s*([A-Z-]+)', product['xemt'])
        names = [p for p in sorted(found[1].decode().split('-') if found else ()) if polarization is None or p in polarization]
        folder, targets = cls._targets(product, datadir, names)
        if not names or not all([exists(path) for path in targets.values()]):
            return None
        return cls._record(product, 'skipped', names, folder)

    @staticmethod
    def _published(url, scenes=None):
        """
        The supported products of a web page or of one ZIP file: the fields of utils_saocom.parse_xemt with 'xemt', 'url'
        (the ZIP file) and 'member' (the product ZIP in it). Only the directories and the side files are read. Those of
        ``scenes`` (safeload); an unknown one raises.

        Examples
        --------
        >>> CONAE._published('https://catalogos.conae.gov.ar/catalogo/catalogoSatSaocomAdel_en.html')
        """
        import io
        import re
        import zipfile
        from concurrent.futures import ThreadPoolExecutor
        from html import unescape
        from urllib.parse import urljoin, urlparse
        from .HTTP import HTTPRangeReader, fetch
        from .utils_saocom import is_product, parse_xemt

        def is_zip(address):
            """Whether an address names a ZIP file.

            Examples
            --------
            >>> is_zip('https://host/EOL1ASARSAO1A825327.ZIP')
            True
            """
            return urlparse(address).path.lower().endswith('.zip')

        links = [url]
        if not is_zip(url):
            page = bytes(fetch(url)).decode('utf-8', 'replace')
            links = [urljoin(url, unescape(link)) for link in re.findall(r'href\s*=\s*["\']([^"\']+)', page, re.I)]
            links = [link for link in dict.fromkeys(links) if is_zip(link) and urlparse(link).netloc == urlparse(url).netloc]

        def look(link):
            """The products in a ZIP file and the reasons against the others.

            Examples
            --------
            >>> look('https://host/EOL1ASARSAO1A825327.ZIP')
            """
            found, refused = [], []
            with HTTPRangeReader(link) as raw, zipfile.ZipFile(io.BufferedReader(raw, 1 << 16)) as archive:
                names = {os.path.splitext(name)[0]: name for name in archive.namelist() if name.lower().endswith('.zip')}
                for name in archive.namelist():
                    path, extension = os.path.splitext(name)
                    stem = path.rsplit('/', 1)[-1]
                    if extension != '.xemt' or not is_product(stem) or path not in names:
                        continue
                    xemt = archive.read(name)
                    try:
                        product = parse_xemt(xemt.decode('utf-8'), stem)
                    except ValueError as e:
                        refused.append(str(e))
                        continue
                    found.append(dict(product, xemt=xemt, url=link, member=names[path]))
            return found, refused

        with ThreadPoolExecutor(4) as pool:
            looked = list(pool.map(look, links))
        products = [product for found, _ in looked for product in found]
        refused = [reason for _, reasons in looked for reason in reasons]
        for reason in refused:
            print(f'NOTE: {reason}.')
        if not products:
            raise FileNotFoundError(f'no supported SAOCOM product in the {len(links)} ZIP files of {url}')
        if scenes is None:
            return products
        if isinstance(scenes, str):
            scenes = list(filter(None, map(str.strip, scenes.split('\n'))))
        named = {product['id']: product for product in products}
        unknown = [scene for scene in scenes if scene not in named]
        if unknown:
            raise FileNotFoundError(f"no such SAOCOM product in {url}: {', '.join(unknown)}")
        return [named[scene] for scene in scenes]

    @classmethod
    def _fetched(cls, product, datadir, bbox, skip_exist):
        """
        Download a product of _published into a temporary folder and store it: its row of safeload's table.

        Examples
        --------
        >>> CONAE._fetched(product, 'data', bbox, True)
        """
        import tempfile
        from glob import escape
        from .HTTP import unzip

        stored = cls._stored(product, datadir) if skip_exist else None
        if stored is not None:
            return stored
        cls._check(product, bbox)
        with tempfile.TemporaryDirectory(prefix='.saocom_', dir=datadir) as folder:
            unzip(product['url'], folder, pattern=escape(product['member']))
            return cls._store(dict(product, zip=os.path.join(folder, product['member'])), datadir, bbox, skip_exist)

    @classmethod
    def _store(cls, product, datadir, bbox, skip_exist, polarization=None, remote=None):
        """
        Store one product (utils_saocom.parse_xemt with its 'zip' path and 'xemt' bytes): its row of safeload's table.

        A scene that is not complete is written whole, so that its polarizations always come from one product and hold the
        same lines. When a polarization fails, the files written before it stay: each is complete, and the next call writes
        the scene again.

        The folder of the scene stays, even with nothing in it: the callers remove it (_remove_empty).

        polarization: the list of those to store, None for all. remote: the _RemoteFile of a product ZIP on the server;
        only the parts of the images that the crop needs are read from it.

        Examples
        --------
        >>> CONAE._store(product, 'data', None, True)
        """
        import zipfile
        from .utils_files import exists
        from .ASF import _RangeReader
        from .utils_saocom import (CropImage, bbox_layers, check_extent, crop_window, images, parse_annotation,
                                   write_slc)

        reader = None if remote is None else _RangeReader(remote.read, product['size'])
        try:
            archive = zipfile.ZipFile(reader or product['zip'])
        except zipfile.BadZipFile as e:
            if reader is not None and getattr(reader, 'error', None):
                raise reader.error from None
            raise ValueError(f"{product['zip']} is not a complete ZIP file ({e}): download it again") from None
        with archive:
            members, config = images(archive)
            for p in polarization or ():
                if p not in members:
                    print(f"WARNING: {product['id']} has no {p}, only {', '.join(members)}")
            members = {p: member for p, member in members.items() if polarization is None or p in polarization}
            if not members:
                return cls._record(product, 'no such polarization', [])
            folder, targets = cls._targets(product, datadir, members)
            # every file is checked, so that an empty one raises
            if all([exists(path) for path in targets.values()]) and skip_exist:
                return cls._record(product, 'skipped', list(members), folder)
            annotations = {p: archive.read(member.filename + '.xml') for p, member in members.items()}
            rasters = {p: parse_annotation(xml) for p, xml in annotations.items()}
            if len({(raster['lines'], raster['pixels']) for raster in rasters.values()}) != 1:
                raise ValueError(f"{product['zip']}: the polarizations differ in size")
            raster = next(iter(rasters.values()))
            rows, layers = None, None
            if bbox is not None:
                layers = bbox_layers(raster, bbox)
                check_extent(layers, (0, raster['lines'], 0, raster['pixels']), _MIN_CROP_PIXELS)
                rows = crop_window(layers, raster['lines'], _LINE_BLOCK, _LINE_MARGIN)
            os.makedirs(folder, exist_ok=True)
            for p, member in members.items():
                source = None
                if remote is not None:
                    source = CropImage(remote.member(reader, member), member, rasters[p],
                                       rows or (0, raster['lines']), folder, lambda n: remote.progress(0, n),
                                       None if layers is None else lambda first, end: check_extent(
                                           layers, (first, end, 0, raster['pixels']), _MIN_CROP_PIXELS))
                write_slc(archive, member, rasters[p], targets[p],
                          {'xemt': product['xemt'], 'annotation': annotations[p], 'config': archive.read(config)},
                          {'product': product['id'], 'orbit': product['orbit']}, rows, layers, _MIN_CROP_PIXELS, source)
        return cls._record(product, 'created', list(members), folder)

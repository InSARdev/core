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
Sentinel-1 orbit (EOF) files, chosen by their names alone:

    S1A_OPER_AUX_POEORB_OPOD_20210207T122351_V20210117T225942_20210119T005942.EOF

holds the mission, the product (POEORB precise, RESORB restituted), the production time and the validity start
and stop. One mission and day can have several orbit files: a RESORB is produced every orbit and the validity
windows overlap, and a POEORB can be produced again for the same window (reprocessed). A scene takes, among the
files of its own mission whose validity covers its time with the downloader's margins, a precise orbit first,
then the newest production. The Sentinel-1 burst downloaders (ASF.download, CDSE.download, PyGMTSAR.safeload)
and ASF.update, CDSE.update choose the file of each burst this way from the orbit server's index and store its
records around the burst in the burst itself (set_orbit: the SLC burst's annotation, the RAW burst's manifest);
the processing reads only that stored orbit (stored_orbit), never a separate orbit file. PyGMTSAR.safeload selects the
same way among the orbit files next to local SAFE archives (parse_files) and stores the orbit in each burst it translates.
"""
import os
import re
from datetime import datetime, timedelta
from typing import NamedTuple

from .HTTP import NotFound


class OrbitNotFound(NotFound, ValueError):
    """An orbit index was read and lists no orbit file of the mission covering a scene time: a retry cannot change
    it (HTTP.final), and it is a ValueError, as before."""


# the orbit file name, as it is on disk (.EOF) and in the orbit server index (.EOF.zip)
_NAME = re.compile(r'^(?P<mission>S1[A-Z])_OPER_AUX_(?P<product>POEORB|RESORB)_OPOD_(?P<production>\d{8}T\d{6})'
                   r'_V(?P<start>\d{8}T\d{6})_(?P<stop>\d{8}T\d{6})\.EOF(?:\.zip)?$')
_TIME = '%Y%m%dT%H%M%S'


class Orbit(NamedTuple):
    """An orbit file: its name as given and the fields of the name."""
    name: str
    mission: str
    product: str
    production: datetime
    start: datetime
    stop: datetime


def parse(name: str) -> Orbit:
    """
    Parse a Sentinel-1 orbit file name.

    Parameters
    ----------
    name : str
        The orbit file name or path, with the .EOF or .EOF.zip extension.

    Returns
    -------
    Orbit
        The name as given, the mission (S1A, S1B, ...), the product (POEORB or RESORB), the production time and
        the validity start and stop times (UTC, naive).

    Raises
    ------
    ValueError
        If the name is not the name of a POEORB or RESORB orbit file.
    """
    base = os.path.basename(name)
    match = _NAME.match(base)
    if match is None:
        raise ValueError(f'Not a Sentinel-1 POEORB or RESORB orbit file name: {base}')
    production, start, stop = (datetime.strptime(match.group(key), _TIME) for key in ('production', 'start', 'stop'))
    return Orbit(name, match.group('mission'), match.group('product'), production, start, stop)


def parse_files(names, root_dir=None) -> list:
    """
    Parse the orbit file names found in a directory; a name that is not an orbit file name is ignored with a note.

    Parameters
    ----------
    names : iterable of str
        The file names.
    root_dir : str, optional
        The directory of the files: an empty orbit file in it raises (utils_files.exists), as a selected one
        cannot be read. The files are not checked when None.

    Returns
    -------
    list of Orbit
        The parsed orbit files.
    """
    orbits = []
    for name in names:
        try:
            orbit = parse(name)
        except ValueError as e:
            print(f'NOTE: {e}. The file is ignored.')
            continue
        if root_dir is not None:
            from .utils_files import exists
            exists(os.path.join(root_dir, name))
        orbits.append(orbit)
    return orbits


def margins(offset_start=None, offset_end=None) -> tuple:
    """
    Return the margins inside the validity window that a covered time needs.

    The defaults are the downloader's EOF.orbit_offset_start and EOF.orbit_offset_end, read at the call, so that
    a change of them applies to the scan as well as to the download.
    """
    if offset_start is None or offset_end is None:
        from .EOF import EOF
        offset_start = EOF.orbit_offset_start if offset_start is None else offset_start
        offset_end = EOF.orbit_offset_end if offset_end is None else offset_end
    return offset_start, offset_end


def covers(orbit: Orbit, time, offset_start=None, offset_end=None) -> bool:
    """
    Check that the validity of an orbit file covers a time with the margins.

    Parameters
    ----------
    orbit : Orbit
        The parsed orbit file.
    time : datetime.datetime or pandas.Timestamp
        The scene time (UTC, naive).
    offset_start, offset_end : datetime.timedelta, optional
        The margins after the validity start and before the validity stop. Default EOF.orbit_offset_start and
        EOF.orbit_offset_end.

    Returns
    -------
    bool
        True when validity start + offset_start <= time <= validity stop - offset_end.
    """
    offset_start, offset_end = margins(offset_start, offset_end)
    return orbit.start + offset_start <= time <= orbit.stop - offset_end


def select(orbits, mission: str, time, offset_start=None, offset_end=None):
    """
    Select the orbit file of a scene.

    Among the files of the scene's mission that cover the scene time, a precise orbit (POEORB) first, then the
    newest production (then the later validity, as the names sort).

    Parameters
    ----------
    orbits : iterable of Orbit
        The candidate orbit files.
    mission : str
        The mission of the scene (S1A, S1B, ...).
    time : datetime.datetime or pandas.Timestamp
        The scene time (UTC, naive).
    offset_start, offset_end : datetime.timedelta, optional
        The margins, see covers().

    Returns
    -------
    str or None
        The name of the selected file as given, None when no file of the mission covers the time.
    """
    offset_start, offset_end = margins(offset_start, offset_end)
    candidates = [orbit for orbit in orbits
                  if orbit.mission == mission and covers(orbit, time, offset_start, offset_end)]
    if not candidates:
        return None
    return max(candidates, key=lambda orbit: (orbit.product == 'POEORB', orbit.production,
                                              orbit.start, orbit.stop)).name


# the seconds of orbit kept in a burst annotation before the burst start and after the burst stop
ORBIT_MARGIN = 120.0
# the time of an orbit state vector, as an orbit file (without its UTC= prefix) and a burst annotation write it
_OSV_TIME = '%Y-%m-%dT%H:%M:%S.%f'


def osv_records(content, windows) -> list:
    """
    The orbit state vectors of a Sentinel-1 orbit (EOF) file inside time windows, with their texts as the file
    writes them.

    Parameters
    ----------
    content : bytes
        The orbit file.
    windows : iterable of tuple
        The (start, stop) windows, naive UTC datetimes; a state vector at a window end is inside it.

    Returns
    -------
    list of tuple
        The records (time, x, y, z, vx, vy, vz) of the state vectors inside any window, in file order: the UTC
        time without its UTC= prefix and the texts of X, Y, Z, VX, VY and VZ, all str, never converted to numbers.

    Raises
    ------
    ValueError
        If the content holds no Data_Block/List_of_OSVs/OSV records.
    """
    import xml.etree.ElementTree as ET

    osvs = ET.fromstring(content).findall('Data_Block/List_of_OSVs/OSV')
    if not osvs:
        raise ValueError('Not a Sentinel-1 orbit file: no List_of_OSVs records')
    windows = list(windows)
    records = []
    for osv in osvs:
        time = osv.findtext('UTC').removeprefix('UTC=')
        when = datetime.strptime(time, _OSV_TIME)
        if any(start <= when <= stop for start, stop in windows):
            records.append((time,) + tuple(osv.findtext(key) for key in ('X', 'Y', 'Z', 'VX', 'VY', 'VZ')))
    return records


def _bracket(records, start, stop):
    """
    The records from the last one at or before start to the first one at or after stop, ends included.

    Parameters
    ----------
    records : list of tuple
        The records as osv_records() returns them, sorted by time.
    start, stop : datetime.datetime
        The times to bracket (UTC, naive).

    Returns
    -------
    list of tuple or None
        The bracketing records, None when no record is at or before start or none is at or after stop.
    """
    times = [datetime.strptime(record[0], _OSV_TIME) for record in records]
    before = [index for index, time in enumerate(times) if time <= start]
    after = [index for index, time in enumerate(times) if time >= stop]
    if not before or not after:
        return None
    return list(records[before[-1]:after[0] + 1])


def set_orbit(annotation, source, records, span=None) -> bytes:
    """
    Store the orbit of a burst in its annotation: the orbit list of the annotation is replaced by the records of
    an orbit file around the burst, ORBIT_MARGIN seconds before its start and after its stop, tagged by the file.

    The annotation of an SLC burst holds its orbit list (generalAnnotation/orbitList), and the burst start and
    stop are read from it. A RAW burst's manifest (the RAW product's manifest.safe, an XFDU document) has none:
    the list is put as the last element of its root, at the indentation of the root's last element, and the burst
    start and stop are given (span); a list stored before is replaced.

    Parameters
    ----------
    annotation : bytes
        A stored burst annotation: a <product> with exactly one swathTiming/burstList/burst, or a RAW burst's
        manifest (an <xfdu:XFDU>).
    source : str
        The orbit file name (.EOF, without .zip).
    records : list of tuple
        The records of the orbit file as osv_records() returns them, sorted by time.
    span : tuple of datetime.datetime, optional
        (start, stop) of a RAW burst (naive UTC), required for a manifest; None for an SLC annotation.

    Returns
    -------
    bytes
        The annotation with its <orbitList> replaced by (a manifest: given) <orbitList count="N" source="SOURCE">
        and one <orbit> per kept record, in the layout of the file; every other byte is kept.

    Raises
    ------
    utils_eof.OrbitNotFound
        If the records do not cover the burst with the margins (final for HTTP.final, not retried).
    ValueError
        If the source is not an orbit file name, the annotation of an SLC burst has not exactly one orbit list,
        a manifest has several or no span is given for it, or a span is given for an SLC annotation.
    """
    import xml.etree.ElementTree as ET

    parse(source)
    root = ET.fromstring(annotation)
    manifest = root.tag.endswith('}XFDU')
    if manifest != (span is not None):
        raise ValueError('Expected the span of a RAW burst for its manifest, and no span for an SLC annotation')
    if manifest:
        start, stop = span
    else:
        start = datetime.strptime(root.findtext('swathTiming/burstList/burst/azimuthTime'), _OSV_TIME)
        lines_per_burst = int(root.findtext('swathTiming/linesPerBurst'))
        interval = float(root.findtext('imageAnnotation/imageInformation/azimuthTimeInterval'))
        # the burst stop as utils_S1.burst_xmls computes it
        stop = start + timedelta(seconds=(lines_per_burst - 1) * interval)
    low = start - timedelta(seconds=ORBIT_MARGIN)
    high = stop + timedelta(seconds=ORBIT_MARGIN)
    kept = _bracket(records, low, high)
    if kept is None:
        raise OrbitNotFound(f'ERROR: the orbit {source} does not cover the burst from {low} to {high}.')

    matches = list(re.finditer(rb'<orbitList\b[^>]*>.*?</orbitList>', annotation, re.S))
    if manifest:
        if len(matches) > 1:
            raise ValueError(f'Expected at most one orbitList in the manifest, found {len(matches)}')
        if matches:
            # the list stored before is removed with the line it was put on
            match = matches[0]
            begin = _line_start(annotation, match.start())
            if begin is not None:
                annotation = annotation[:begin] + annotation[match.end() + 1:]
            else:
                annotation = annotation[:match.start()] + annotation[match.end():]
        # before the closing tag of the root, at the indentation of the root's last element
        close = annotation.rindex(b'</')
        begin = _line_start(annotation, close)
        if begin is None:
            return annotation[:close] + _orbit_list(kept, source, '', '', '') + annotation[close:]
        last = annotation.rfind(b'\n', 0, begin - 1) + 1
        line = annotation[last:begin]
        pad = line[:len(line) - len(line.lstrip(b' \t'))].decode()
        unit = pad[len(annotation[begin:close].decode()):] or '  '
        return (annotation[:begin] + pad.encode() + _orbit_list(kept, source, '\n', pad, unit) + b'\n'
                + annotation[begin:])

    if len(matches) != 1:
        raise ValueError(f'Expected one orbitList in the annotation, found {len(matches)}')
    match = matches[0]
    # the indentation of the list when its tag starts a line (pretty xmltodict layout), two levels deep
    begin = _line_start(annotation, match.start())
    if begin is not None:
        newline, pad = '\n', annotation[begin:match.start()].decode()
    else:
        newline, pad = '', ''
    element = _orbit_list(kept, source, newline, pad, pad[:len(pad) // 2])
    return annotation[:match.start()] + element + annotation[match.end():]


def _line_start(text, position):
    """The start of the line of position when only spaces and tabs are before it on its line (the tag starts the
    line), else None."""
    begin = position
    while begin > 0 and text[begin - 1:begin] in (b' ', b'\t'):
        begin -= 1
    if begin > 0 and text[begin - 1:begin] == b'\n':
        return begin
    return None


def _orbit_list(kept, source, newline, pad, unit) -> bytes:
    """The <orbitList count="N" source="SOURCE"> element of the records kept, one <orbit> each: its lines joined by
    newline, the list at the indentation pad (its first line not indented: it follows the text before it) and each
    level within it one unit deeper."""
    one, two, three = pad + unit, pad + unit * 2, pad + unit * 3
    parts = [f'<orbitList count="{len(kept)}" source="{source}">']
    for time, x, y, z, vx, vy, vz in kept:
        parts += [f'{one}<orbit>',
                  f'{two}<time>{time}</time>',
                  f'{two}<frame>Earth Fixed</frame>',
                  f'{two}<position>',
                  f'{three}<x>{x}</x>',
                  f'{three}<y>{y}</y>',
                  f'{three}<z>{z}</z>',
                  f'{two}</position>',
                  f'{two}<velocity>',
                  f'{three}<x>{vx}</x>',
                  f'{three}<y>{vy}</y>',
                  f'{three}<z>{vz}</z>',
                  f'{two}</velocity>',
                  f'{one}</orbit>']
    parts.append(f'{pad}</orbitList>')
    return newline.join(parts).encode()


def stored_orbit(path):
    """
    The orbit stored in a burst annotation, or in a RAW burst's manifest, by set_orbit().

    Parameters
    ----------
    path : str
        The annotation file, or the RAW burst's manifest (.safe).

    Returns
    -------
    tuple or None
        (source, records): the orbit file name and the records (time, x, y, z, vx, vy, vz), all str, the texts
        as stored; None for an annotation or a manifest as ESA wrote it (no orbit list with a source attribute).

    Raises
    ------
    xml.etree.ElementTree.ParseError
        If the file is not XML.
    """
    import xml.etree.ElementTree as ET

    root = ET.parse(path).getroot()
    # the orbit list of an SLC annotation, or the one set_orbit put in a RAW burst's manifest
    orbits = root.find('generalAnnotation/orbitList')
    if orbits is None:
        orbits = root.find('orbitList')
    source = None if orbits is None else orbits.get('source')
    if source is None:
        return None
    keys = ('time', 'position/x', 'position/y', 'position/z', 'velocity/x', 'velocity/y', 'velocity/z')
    return source, [tuple(orbit.findtext(key) for key in keys) for orbit in orbits.findall('orbit')]

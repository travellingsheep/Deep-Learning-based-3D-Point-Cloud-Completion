"""Serve the prepared viewer on this computer only."""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    static = Path(__file__).resolve().parent / 'static'
    if not (static / 'data/manifest.json').is_file():
        parser.error('Data missing. Run: python pointcloud-viewer/build_data.py')
    handler = partial(SimpleHTTPRequestHandler, directory=str(static))
    with ThreadingHTTPServer(('127.0.0.1', args.port), handler) as server:
        print(f'Point cloud viewer: http://127.0.0.1:{args.port}', flush=True)
        print('Press Ctrl+C to stop.', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()

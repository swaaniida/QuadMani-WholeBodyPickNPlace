"""One browser window split into two independent Viser viewpoint panes."""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser

from view_temporal import latest_recording


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        return int(sock.getsockname()[1])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('session',type=Path,nargs='?',help='Defaults to latest temporal recording')
    p.add_argument('--port',type=int,default=0,help='Optional left Viser port; otherwise choose three available ports')
    args=p.parse_args();session=(args.session if args.session is not None else latest_recording()).resolve()
    ports=[args.port or free_port(),free_port(),free_port()]
    while ports[1]==ports[0]:ports[1]=free_port()
    while ports[2] in ports[:2]:ports[2]=free_port()
    entry=Path(__file__).with_name('view_temporal.py')
    sync_file=Path(tempfile.gettempdir())/('graspgenx-temporal-'+hashlib.sha1(str(session).encode()).hexdigest()[:12]+'.json')
    sync_file.unlink(missing_ok=True)
    jobs=[]
    try:
        for port,preset,role in ((ports[0],'oblique','leader'),(ports[1],'side','follower')):
            jobs.append(subprocess.Popen([sys.executable,str(entry),str(session),'--port',str(port),
                '--view-preset',preset,'--no-browser','--sync-file',str(sync_file),'--sync-role',role],cwd=Path(__file__).parent))
        time.sleep(2)
        if any(job.poll() is not None for job in jobs):raise RuntimeError('Viser failed to start; check ports 8080 and 8081.')
        class Page(BaseHTTPRequestHandler):
            def do_GET(self):
                body=f'''<!doctype html><html><head><meta charset="utf-8"><title>Selected grasp · split viewpoints</title>
<style>*{{box-sizing:border-box}}html,body{{margin:0;width:100%;height:100%;overflow:hidden;background:#111;color:#fff;font:14px sans-serif}}#main{{position:fixed;inset:0;width:100vw;height:100vh;border:0}}#secondClip{{position:fixed;z-index:4;left:300px;right:340px;top:50vh;height:50vh;overflow:hidden;pointer-events:auto;background:#15191f;border-top:2px solid #c8cdd3}}#secondView{{position:absolute;left:-300px;top:-50vh;width:100vw;height:100vh;border:0}}</style></head><body>
<iframe id="main" src="http://127.0.0.1:{ports[0]}"></iframe>
<div id="secondClip"><iframe id="secondView" src="http://127.0.0.1:{ports[1]}"></iframe></div>
</body></html>'''.encode()
                self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
            def log_message(self,*_):pass
        host=ThreadingHTTPServer(('127.0.0.1',ports[2]),Page)
        thread=threading.Thread(target=host.serve_forever,daemon=True);thread.start()
        url=f'http://127.0.0.1:{ports[2]}'
        print(f'SESSION: {session}\nOne Viser window with full-height side tabs and vertically split 3D views: {url}\nTop timeline drives the exact recorded sample shown below. RGB/depth/mask are shown once in the side panel.',flush=True)
        webbrowser.open(url)
        while all(job.poll() is None for job in jobs):time.sleep(.5)
    except KeyboardInterrupt:pass
    finally:
        if 'host' in locals():host.shutdown();host.server_close()
        for job in jobs:
            if job.poll() is None:job.terminate()
        for job in jobs:
            try:job.wait(timeout=5)
            except subprocess.TimeoutExpired:job.kill()


if __name__=='__main__':main()

"""Convert current training URDF visuals, export recorded PhysX poses only."""
from pathlib import Path
import sys,json,xml.etree.ElementTree as ET,subprocess
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'low-level-as2piper-head-orin-deploy/force_ablation'))
from render_checkpoint_video import ExactURDF
for name in (sys.argv[1:] or ['ground64','motion36']):
 folder=OUT/('current_'+name);meta=json.loads((folder/'metadata.json').read_text());xml=folder/'render_0.xml'
 c=ExactURDF(Path(meta['urdf']),xml,{'time_step_s':.002,'gravity_m_s2':-9.81},'replay')
 body=c.make_link('base_link',c.world,{'pos':'0 0 0'});ET.SubElement(body,'freejoint',name='base_free')
 for mesh in c.assets.findall('mesh'):mesh.set('file',str((folder/mesh.get('file')).resolve()))
 ET.ElementTree(c.root).write(xml,encoding='utf-8',xml_declaration=True)
 subprocess.run([sys.executable,str(ROOT/'reports/ee_ground_compare_20261114/viewer/export_replay.py'),'--data',str(folder),'--output',str(OUT/('export_'+name))],check=True)

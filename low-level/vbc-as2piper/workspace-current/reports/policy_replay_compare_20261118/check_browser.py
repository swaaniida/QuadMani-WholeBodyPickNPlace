from pathlib import Path
import json
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
URL='http://127.0.0.1:8774/comparison_20261118/'
checks={};errors=[]
with sync_playwright() as pw:
 browser=pw.chromium.launch(headless=True,args=['--no-sandbox','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader'])
 context=browser.new_context(viewport={'width':1500,'height':980})
 page=context.new_page();page.on('pageerror',lambda e:errors.append(str(e)))
 for scenario,duration in [('motion36_vy0',36),('ground64',64)]:
  page.goto(URL+'?scenario='+scenario,wait_until='load',timeout=90000)
  page.wait_for_function('window.__replayState?.ready',timeout=90000)
  page.wait_for_function('window.__replay.stats().triangles>1000',timeout=90000)
  assert page.evaluate('window.__replayState.duration')==duration
  assert page.evaluate('window.__replayState.compare')
  assert page.locator('#checkpoint option').count()==6
  labels=page.locator('.tag b').all_text_contents();
  assert all(v.startswith('이전 200N') for v in labels[:3]) and all(v.startswith('현재 70N') for v in labels[3:])
  boxes=page.locator('.panel').evaluate_all('(els)=>els.map(e=>{let r=e.getBoundingClientRect();return {x:r.x,y:r.y,width:r.width,height:r.height}})')
  assert abs(boxes[0]['y']-boxes[2]['y'])<1 and boxes[3]['y']>boxes[0]['y']
  assert all(abs(boxes[j]['x']-boxes[j+3]['x'])<1 for j in range(3))
  assert boxes[0]['x']<boxes[1]['x']<boxes[2]['x']
  assert labels[-1].startswith('현재 70N') and labels[0].startswith('이전 200N')
  page.evaluate('window.__replay.seek(18)');page.wait_for_function('window.__replayState.time===18')
  page.click('[data-view=side]');page.wait_for_timeout(250)
  assert page.evaluate('document.fonts.check("14px ReplayKorean")')
  page.screenshot(path=str(OUT/(scenario+'_comparison.png')))
  data=page.evaluate('window.__replayState');checks[scenario]={'state':data,'labels':labels,'grid_2rows_3columns':True,'boxes':boxes,'triangles':page.evaluate('window.__replay.stats().triangles'),'font_loaded':True}
  page.click('#mode');page.wait_for_function('!window.__replayState.compare')
  page.select_option('#checkpoint','5');page.wait_for_function('window.__replayState.selected===5')
  before=page.evaluate('window.__replay.getCameras()[5]');page.click('[data-view=home]');page.wait_for_timeout(200)
  after=page.evaluate('window.__replay.getCameras()[5]');assert before!=after
  box=page.locator('.panel.active').bounding_box();x=box['x']+box['width']*.5;y=box['y']+box['height']*.5
  page.mouse.move(x,y);page.mouse.down();page.mouse.move(x+70,y+30,steps=5);page.mouse.up();page.mouse.wheel(0,-100);page.wait_for_timeout(200)
  assert after!=page.evaluate('window.__replay.getCameras()[5]')
  page.click('#play');page.wait_for_function('window.__replayState.time>18.2');page.click('#play');page.wait_for_function('!window.__replayState.playing')
  checks[scenario]['orbit_zoom_play_pause']=True
  page.screenshot(path=str(OUT/(scenario+'_current45k.png')))
 # Test the downloadable standalone artifact with external network disabled.
 context.set_offline(True);requests=[]
 page.on('request',lambda r:requests.append(r.url) if r.url.startswith(('http:','https:')) else None)
 html=ROOT/'reports/ee_ground_compare_20261114/viewer/comparison_20261118/downloads/as2piper_200N_vs_70N_3d_offline.html'
 page.goto(html.as_uri(),wait_until='load',timeout=90000);page.wait_for_function('window.__replayState?.ready',timeout=90000)
 page.wait_for_function('window.__replay.stats().triangles>1000',timeout=90000)
 assert page.evaluate('window.__replayState.compare');checks['offline_file_ready']=True
 assert not requests;assert not errors
 checks['external_offline_requests']=requests;checks['page_errors']=errors
 browser.close()
(OUT/'browser_checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2));print(json.dumps(checks,ensure_ascii=False,indent=2))

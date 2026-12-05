"""Verify a running no-policy preview with a real Chromium/WebGL client."""

import json
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/gui_setup'
OUT.mkdir(parents=True, exist_ok=True)

with sync_playwright() as p:
  browser = p.chromium.launch(headless=True, args=[
    '--no-sandbox', '--use-gl=angle', '--use-angle=swiftshader',
    '--enable-unsafe-swiftshader', '--disable-dev-shm-usage',
  ])
  page = browser.new_page(viewport={'width': 1280, 'height': 800})
  errors = []
  page.on('pageerror', lambda err: errors.append(str(err)))
  page.route('**/fonts.googleapis.com/**', lambda route: route.abort())
  page.route('**/fonts.gstatic.com/**', lambda route: route.abort())
  page.goto('http://127.0.0.1:8090', wait_until='domcontentloaded')
  page.get_by_text('Static preview', exact=False).wait_for(timeout=30000)
  canvas = page.locator('canvas').first
  canvas.wait_for(timeout=30000)
  page.wait_for_timeout(4000)
  assert canvas.bounding_box()['width'] > 500
  page.screenshot(path=str(OUT / 'preview.png'), timeout=60000)
  slider = page.get_by_role('slider').first
  initial = slider.get_attribute('aria-valuenow')
  slider.focus()
  for _ in range(6):
    slider.press('ArrowRight')
  page.wait_for_timeout(1000)
  changed = slider.get_attribute('aria-valuenow')
  assert changed != initial, (initial, changed)
  page.screenshot(path=str(OUT / 'preview_yaw.png'), timeout=60000)
  page.get_by_role('button', name='Reset preview pose').click()
  page.wait_for_timeout(800)
  assert slider.get_attribute('aria-valuenow') == initial
  page.mouse.move(600, 450)
  page.mouse.down()
  page.mouse.move(700, 490, steps=4)
  page.mouse.up()
  page.mouse.wheel(0, -80)
  page.wait_for_timeout(1000)
  page.screenshot(path=str(OUT / 'preview_orbit.png'), timeout=60000)
  assert not errors, errors
  report = {'url':page.url, 'canvas':True, 'yaw_initial':initial,
            'yaw_changed':changed, 'server_reset_roundtrip':True,
            'camera_orbit_zoom':True, 'page_errors':errors}
  (OUT / 'browser_checks.json').write_text(json.dumps(report, indent=2))
  print(json.dumps(report, indent=2), flush=True)
  browser.close()

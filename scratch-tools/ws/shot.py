import sys
from playwright.sync_api import sync_playwright
S,exe=sys.argv[1:3]
with sync_playwright() as p:
    b=p.chromium.launch(executable_path=exe,args=['--no-sandbox','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist','--allow-file-access-from-files'])
    def page(w,h,scheme='light'):
        c=b.new_context(viewport=dict(width=w,height=h),color_scheme=scheme); g=c.new_page(); g.on('console',lambda m:print('console',m.type,m.text[:300])); g.on('pageerror',lambda e:print('ERROR',str(e)[:400])); g.route('**fonts.g*/**',lambda r:r.abort()); g.goto('file://'+S+'/page/index.html'); g.wait_for_timeout(700); return g
    g=page(1280,900); g.screenshot(path=S+'/s1.png'); click=lambda t:(g.get_by_role('button',name=t,exact=True).click(),g.wait_for_timeout(500))
    click('옆'); click('제외 영역'); g.locator('#stage').screenshot(path=S+'/s2.png'); click('제외 영역'); click('위'); g.locator('#stage').screenshot(path=S+'/s3.png'); click('겹치기'); click('옆'); g.locator('#stage').screenshot(path=S+'/s4.png')
    click('reBot만'); click('비스듬히'); click('바닥 0~15 cm'); click('그리퍼 방향'); g.locator('#stage').screenshot(path=S+'/s5.png'); print(g.inner_text('#share'))
    box=g.locator('#c').bounding_box(); g.mouse.move(box['x']+300,box['y']+200); g.mouse.down(); g.mouse.move(box['x']+420,box['y']+240); g.mouse.up(); g.keyboard.press('ArrowLeft'); g.wait_for_timeout(300)
    g.set_viewport_size(dict(width=1280,height=900)); g.screenshot(path=S+'/s6.png',full_page=True); print('overflow',g.evaluate('document.documentElement.scrollWidth-innerWidth'))
    g=page(400,860,'dark'); g.screenshot(path=S+'/s7.png',full_page=True); print('overflow',g.evaluate('document.documentElement.scrollWidth-innerWidth')); b.close()

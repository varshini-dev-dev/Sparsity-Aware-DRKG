# scripts/patch_banner_layout.py
import re

with open("18_master_dashboard.py", "r", encoding="utf-8") as f:
    code = f.read()

# 1. Update CSS for fallback-alert to be placed below the top-right controls with a dismiss button, clean styling, and zero overlap
old_alert_css = """    /* WebGL Status & Fallback Notification Banner - Centered, elevated z-index */
    #fallback-alert {
      display: none; position: absolute; top: 14px; left: 50%; transform: translateX(-50%);
      width: auto; max-width: 580px; padding: 9px 18px; color: #FBD38D;
      background: rgba(45, 55, 72, 0.94); backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
      border: 1px solid #ED8936; border-radius: 8px; font-size: 12px; line-height: 1.4;
      text-align: center; box-shadow: 0 8px 24px rgba(0, 0, 0, 0.55); z-index: 35;
      pointer-events: auto;
    }
    #fallback-alert b { color: #F6AD55; }"""

new_alert_css = """    /* WebGL Status & Fallback Notification Pill - Positioned neatly below controls on top-right, never overlapping HUD */
    #fallback-alert {
      display: none; position: absolute; top: 62px; right: 14px;
      max-width: 380px; padding: 7px 12px; color: #FBD38D;
      background: rgba(30, 41, 59, 0.95); backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
      border: 1px solid rgba(237, 137, 54, 0.7); border-radius: 8px; font-size: 11px; line-height: 1.4;
      text-align: left; box-shadow: 0 6px 20px rgba(0, 0, 0, 0.5); z-index: 25;
      pointer-events: auto; display: none; align-items: center; justify-content: space-between; gap: 8px;
    }
    #fallback-alert b { color: #F6AD55; }
    .alert-close {
      background: none; border: none; color: #CBD5E0; font-size: 14px; font-weight: bold;
      cursor: pointer; padding: 0 4px; line-height: 1; border-radius: 3px;
    }
    .alert-close:hover { color: #FFFFFF; background: rgba(255, 255, 255, 0.1); }"""

# Check for double braces in f-string
old_alert_css_fstring = old_alert_css.replace("{", "{{").replace("}", "}}")
new_alert_css_fstring = new_alert_css.replace("{", "{{").replace("}", "}}")

if old_alert_css_fstring in code:
    code = code.replace(old_alert_css_fstring, new_alert_css_fstring, 1)
    print("Replaced CSS for fallback-alert!")
else:
    print("Could not find old_alert_css_fstring, searching pattern...")
    sub_pattern = r"/\* WebGL Status & Fallback Notification Banner.*?\*/\s*#fallback-alert\s*\{\{.*?\}\}\s*#fallback-alert b\s*\{\{.*?\}\}"
    m = re.search(sub_pattern, code, re.DOTALL)
    if m:
        code = code[:m.start()] + new_alert_css_fstring + code[m.end():]
        print("Replaced CSS using regex!")
    else:
        print("Regex match failed for CSS!")

# 2. Update HTML markup for fallback-alert to include dismiss button
old_html_banner = """  <!-- Non-Overlapping Elevated Status Banner -->
  <div id="fallback-alert">
    ℹ️ <b>Software Render Mode:</b> Hardware WebGL was not detected. Smooth 2D Canvas Neural Visualizer active with full 4-stage replay & controls.
  </div>"""

new_html_banner = """  <!-- Non-Overlapping Pill Status Banner with Dismiss Button -->
  <div id="fallback-alert">
    <div>ℹ️ <b>Software Render Mode:</b> WebGL context unavailable. 2D Canvas Visualizer active with full 4-stage neural replay.</div>
    <button class="alert-close" onclick="document.getElementById('fallback-alert').style.display='none'" title="Dismiss">×</button>
  </div>"""

if old_html_banner in code:
    code = code.replace(old_html_banner, new_html_banner, 1)
    print("Replaced HTML markup for fallback-alert!")
else:
    print("HTML banner pattern not found directly, checking regex...")
    m = re.search(r'<div id="fallback-alert">.*?</div>', code, re.DOTALL)
    if m:
        code = code[:m.start()] + new_html_banner + code[m.end():]
        print("Replaced HTML markup using regex!")

# 3. Update canvas 2D center positioning to account for top HUD panel (shift center down and right slightly so it never hides under HUD)
# In initCanvas2DFallback:
old_center = """      // Node spatial layout positions (centered disease with orbital candidates & bridges)
      const centerX = () => canvas.width / 2;
      const centerY = () => canvas.height / 2 + 10;"""

new_center = """      // Node spatial layout positions (centered disease with orbital candidates & bridges)
      // Offset slightly right and down so top-left candidate nodes don't get covered by the HUD
      const centerX = () => canvas.width > 900 ? (canvas.width * 0.54) : (canvas.width / 2);
      const centerY = () => (canvas.height * 0.52);"""

old_center_f = old_center.replace("{", "{{").replace("}", "}}")
new_center_f = new_center.replace("{", "{{").replace("}", "}}")

if old_center_f in code:
    code = code.replace(old_center_f, new_center_f, 1)
    print("Updated canvas center offsets!")
else:
    print("Could not find old_center_f, checking regex...")
    m = re.search(r"const centerX = \(\) => canvas\.width / 2;\s*const centerY = \(\) => canvas\.height / 2 \+ 10;", code)
    if m:
        code = code[:m.start()] + "const centerX = () => canvas.width > 900 ? (canvas.width * 0.54) : (canvas.width / 2);\n      const centerY = () => (canvas.height * 0.52);" + code[m.end():]
        print("Updated canvas center offsets using regex!")

# 4. In JS initCanvas2DFallback, update alertBanner.style.display
old_banner_show = "alertBanner.style.display = 'block';"
new_banner_show = "alertBanner.style.display = 'flex';"
code = code.replace(old_banner_show, new_banner_show)

with open("18_master_dashboard.py", "w", encoding="utf-8") as f:
    f.write(code)

print("Saved updated 18_master_dashboard.py!")

"""Player add-ons injected into the reveal.js template: a live 'animations on/off' switch."""
SNIPPET = r"""
<script>
(function () {
  // Press  A  (or click the badge) to toggle animations. When OFF, every slide's clip jumps to its
  // final frame as soon as the slide is shown, so you can flip through the deck instantly.
  var skip = false; try { skip = localStorage.getItem('ieslides_skip') === '1'; } catch (e) {}
  var badge = document.createElement('div');
  badge.style.cssText = 'position:fixed;right:12px;bottom:10px;z-index:99;font:600 12px Montserrat,Arial,sans-serif;' +
    'color:#fff;background:rgba(0,0,102,.85);border:1px solid #47BFFF;border-radius:14px;padding:4px 12px;cursor:pointer;opacity:.8';
  function paint() { badge.textContent = 'Animations: ' + (skip ? 'OFF' : 'ON') + '  (A)'; }
  function jump() {
    if (!skip) return;
    var s = Reveal.getCurrentSlide(); if (!s) return;
    var bg = Reveal.getSlideBackground(s); var v = bg && bg.querySelector('video'); if (!v) return;
    var go = function () { if (isFinite(v.duration) && v.duration > 0) { v.currentTime = Math.max(0, v.duration - 0.05); } };
    if (v.readyState >= 1) go(); else v.addEventListener('loadedmetadata', go, { once: true });
  }
  function toggle() { skip = !skip; try { localStorage.setItem('ieslides_skip', skip ? '1' : '0'); } catch (e) {} paint(); jump(); }
  badge.addEventListener('click', toggle);
  document.addEventListener('keydown', function (e) { if (e.key === 'a' || e.key === 'A') toggle(); });
  Reveal.on('slidechanged', function () { setTimeout(jump, 30); setTimeout(jump, 250); });
  Reveal.on('ready', function () { document.body.appendChild(badge); paint(); setTimeout(jump, 300); });
})();
</script>
"""

def patched_template(original_path: str) -> str:
    html = open(original_path, encoding="utf-8").read()
    assert "</body>" in html
    return html.replace("</body>", SNIPPET + "\n</body>")

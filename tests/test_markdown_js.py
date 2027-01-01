"""Her page's markdown renderer (stella/web/markdown.js), run under Node when it's installed (skipped
otherwise). The point: nothing she writes can ever become live HTML or a script link."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

JS = Path(__file__).resolve().parent.parent / "stella" / "web" / "markdown.js"
NODE = shutil.which("node")
ALLOWED = {"p", "br", "strong", "em", "del", "code", "pre", "div", "span", "button", "ul", "ol", "li",
           "blockquote", "hr", "a"}
pytestmark = pytest.mark.skipif(not NODE, reason="Node isn't installed")


def render(*texts):
    script = (f"const m = require({json.dumps(str(JS))});"
              "let d = ''; process.stdin.on('data', c => d += c).on('end', () => "
              "console.log(JSON.stringify(JSON.parse(d).map(m.renderMarkdown))));")
    out = subprocess.run([NODE, "-e", script], input=json.dumps(list(texts)), capture_output=True,
                         text=True, timeout=20, check=True)
    return json.loads(out.stdout)


def test_the_basics():
    bold, lists, code = render("**hi** *there* `x<y`", "- a\n- b\n  - c\n\n1. one\n2. two",
                               "```python\nprint('<b>')\n```")
    assert bold == "<p><strong>hi</strong> <em>there</em> <code>x&lt;y</code></p>"
    assert lists == "<ul><li>a</li><li>b<ul><li>c</li></ul></li></ul><ol><li>one</li><li>two</li></ol>"
    assert "<span>python</span>" in code and 'class="copy"' in code
    assert "print(&#39;&lt;b&gt;&#39;)" in code


def test_links_are_web_only_and_safe():
    good, bad, attr, bare = render("[docs](https://example.com/a?b=1&c=2)",
                                   "[x](javascript:alert(1)) [y](data:text/html,hi) [z](file:///c:/x)",
                                   '[x](https://a.com" onmouseover="alert(1))',
                                   "go to https://example.com/x, now")
    assert good == ('<p><a href="https://example.com/a?b=1&amp;c=2" target="_blank" '
                    'rel="noopener noreferrer">docs</a></p>')
    assert "<a" not in bad and "javascript:alert(1)" in bad
    assert "onmouseover=\"" not in attr and "&quot; onmouseover=&quot;" in attr
    assert '<a href="https://example.com/x"' in bare and "</a>, now" in bare


@pytest.mark.parametrize("evil", [
    "<script>alert(1)</script>", "<img src=x onerror=alert(1)>", "**<b onclick=x>**",
    "```\n</code></pre><script>x</script>\n```", "`</code><script>`", "[<img src=x>](https://a.com)",
    "\u0000 0 \u0000", "<a href='javascript:x'>hi</a>", "> <iframe src=x>", "- <svg onload=x>",
])
def test_nothing_she_writes_becomes_html(evil):
    html = render(evil)[0]
    assert set(re.findall(r"</?([a-zA-Z0-9]+)", html)) <= ALLOWED          # only the renderer's own tags
    assert not re.search(r"<[^>]*\son\w+\s*=", html)                    # and no handlers inside any tag
    assert "\u0000" not in html

import re
from html.parser import HTMLParser
from pathlib import Path

HTML = (Path(__file__).resolve().parents[1] / "site" / "index.html").read_text("utf-8")


class Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts, self.stack, self.skip = [], [], 0

    def handle_starttag(self, tag, attrs):
        if tag not in ("meta", "link", "br", "img", "input"):
            self.stack.append(tag)
        self.skip += tag in ("style", "script")

    def handle_endtag(self, tag):
        assert self.stack and self.stack.pop() == tag, f"unbalanced <{tag}>"
        self.skip -= tag in ("style", "script")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def page_text():
    parser = Text()
    parser.feed(HTML)
    assert not parser.stack, "unclosed tags"
    return " ".join(parser.parts)


def test_html_is_balanced_and_has_basics():
    text = page_text()
    assert '<html lang="en">' in HTML and 'name="viewport"' in HTML and "<title>" in HTML
    assert "Ask a book a question" in text


def test_numbers_match_the_measured_results():
    text = page_text()
    for value in ("0.56", "0.33", "0.67", "0.59", "0.61", "9.9", "10.0", "0.49", "0.44",
                  "3 of 9", "6 of 9", "111 automated tests", "92%"):
        assert value in text
    assert 'style="width:33%"' in HTML and 'style="width:67%"' in HTML


def test_page_is_honest_and_has_no_secrets():
    text = page_text()
    assert "not a live app" in text and "not yet built" in text
    assert not re.search(r"AIza[0-9A-Za-z_\-]{20,}", HTML)
    assert 'id="demo" hidden' in HTML            # no empty video box until a link is added
    assert HTML.count("github.com/") >= 3

"""Render the Muse-Glimmer chat template (tokenizers/glimmer_1_5/chat_template.jinja) without transformers: a passthrough for the
HF-only {% generation %} tag. render(messages, tools, add_generation_prompt) -> prompt text (special tokens as text, tokenized by the runner)."""
import os, jinja2
from jinja2 import nodes
from jinja2.ext import Extension
class Generation(Extension):
    tags = {"generation"}
    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.CallBlock(self.call_method("_pass", []), [], [], body).set_lineno(lineno)
    def _pass(self, caller): return caller()
_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "tokenizers", "glimmer_1_5")
_env = jinja2.Environment(loader=jinja2.FileSystemLoader(_dir), extensions=[Generation]); _env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(Exception(m))
_t = _env.get_template("chat_template.jinja")
def render(messages, tools=None, add_generation_prompt=True, **kw): return _t.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt, **kw)

"""Headless end-to-end test of the Streamlit app (streamlit.testing)."""
from streamlit.testing.v1 import AppTest

from cvmatcher.examples import EXAMPLE_CV as CV, EXAMPLE_JOB as JOB


at = AppTest.from_file("app.py", default_timeout=120).run()
print("boot exception:", at.exception)
assert not at.exception, at.exception

# fill the two text areas (CV paste + job description) and press the button
at.text_area[0].set_value(CV)
at.text_area[1].set_value(JOB)
at.button[0].click().run()

print("run exception:", at.exception)
assert not at.exception, at.exception
print("metrics:")
for m in at.metric:
    print("   ", m.label, "=", m.value, "|", m.delta or "")
print("subheaders:", [h.value for h in at.subheader])
print("markdown blocks:", len(at.markdown))
print("expanders:", [e.label for e in at.expander])

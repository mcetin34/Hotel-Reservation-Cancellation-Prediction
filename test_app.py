from streamlit.testing.v1 import AppTest
from inference import load, options, encode, predict
import pandas as pd

p = load()
values = [2,0,2,1,0,30,2018,8,17,0,0,0,115.,1]
row = dict(zip(p["columns"][:14], values))
row.update(dict.fromkeys(p["categorical_columns"], 0))
manual = pd.DataFrame([values + [1,0,0,0] + [1,0,0,0,0,0,0] + [1,0,0,0,0]], columns=p["columns"])
pd.testing.assert_frame_equal(encode(p,row),manual)
for key in p["categorical_columns"]:
    for code in options(p,key):
        df = encode(p, {**row, key:code})
        assert df.shape == (1,30) and df.at[0,f"{key}_{code}"] == 1
        assert df.iloc[0,14:].sum() == 3

app = AppTest.from_file("app.py").run(timeout=30)
assert not app.exception
for button, days in zip(app.button, [3,30,180], strict=True):
    button.click().run()
    assert not app.exception
    expected = predict(p, {**row, "lead_time":days})
    assert f"<strong>{expected:.1%}</strong>" in app.markdown[1].value
    print(days, expected)
app.selectbox[1].select(6).run()
assert not app.exception
print("Passed")

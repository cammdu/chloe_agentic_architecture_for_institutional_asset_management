

def test_potential_rescaled_when_gdp_rebased_before_potential():
    import pandas as pd
    from regime_model import realtime_key as rk

    class Store:
        q = pd.date_range("1970-01-01", "2003-07-01", freq="QS")
        def as_of(self, sid, d):
            d = pd.Timestamp(d)
            if sid == "GDPPOT":
                return pd.Series(100.0, index=self.q)                       # old units throughout
            return pd.Series(107.0 if d >= pd.Timestamp("2003-12-31") else 100.0, index=self.q)  # GDP rebased Dec 2003
        def history(self, sid):
            class H: table = pd.DataFrame({"realtime_start": [pd.Timestamp("2003-01-31")]})
            return H()

    s = Store()
    assert (rk.potential_in_gdp_units(s, pd.Timestamp("2003-11-30")) == 100.0).all()
    assert abs(rk.potential_in_gdp_units(s, pd.Timestamp("2004-02-29")).iloc[-1] - 107.0) < 1e-9

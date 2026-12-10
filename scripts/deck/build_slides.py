# Builds the pitch deck slides (Slides artifact). Run from the deck folder holding project/; reads data/regime_model/macro_crosses/signal_pnl.json relative to the repo root.
import os
Y,O,P,K="#F7CF46","#E8553A","#EF9FB4","#000000"
NAV=["The idea","Our process","The results","Robustness","The proposal"]
def nav(i): return '<div class="nav">'+"".join(f'<p{" class=\"on\"" if j==i else ""}>{t}</p>' for j,t in enumerate(NAV))+'</div>'
def svg(label,body): return f'<svg viewBox="0 0 150 150" aria-label="{label}">{body}</svg>'
ICON={
"cycle":svg("Four circles for the cycle phases",f'<circle cx="48" cy="48" r="34" fill="{Y}"/><circle cx="104" cy="50" r="30" fill="{O}"/><circle cx="100" cy="106" r="32" fill="{P}"/><circle cx="46" cy="104" r="26" fill="{O}" opacity="0.85"/>'),
"target":svg("A target with a missed dart",f'<circle cx="72" cy="80" r="62" fill="{P}"/><circle cx="72" cy="80" r="40" fill="{Y}"/><circle cx="72" cy="80" r="18" fill="{O}"/><rect x="104" y="6" width="12" height="62" rx="6" fill="{K}" transform="rotate(35 110 37)"/><circle cx="128" cy="24" r="9" fill="{O}"/>'),
"pie":svg("A circle split into three signals",f'<path d="M75 75 L75 12 A63 63 0 0 1 129.6 106.5 Z" fill="{O}"/><path d="M75 75 L129.6 106.5 A63 63 0 0 1 20.4 106.5 Z" fill="{Y}"/><path d="M75 75 L20.4 106.5 A63 63 0 0 1 75 12 Z" fill="{P}"/>'),
"trend":svg("A falling trend line and a shield",f'<path d="M12 40 L52 62 L76 46 L130 104" stroke="{O}" stroke-width="16" fill="none" stroke-linecap="round" stroke-linejoin="round"/><path d="M40 92 L74 80 L108 92 L106 118 Q100 138 74 146 Q48 138 42 118 Z" fill="{Y}"/>'),
"pen":svg("A pen writing a rule",f'<rect x="18" y="18" width="92" height="118" rx="10" fill="{P}"/><rect x="36" y="44" width="56" height="10" rx="5" fill="{K}"/><rect x="36" y="68" width="40" height="10" rx="5" fill="{K}"/><rect x="92" y="30" width="22" height="104" rx="11" fill="{O}" transform="rotate(28 103 82)"/>'),
"shield":svg("A shield",f'<path d="M75 10 L132 32 L128 82 Q118 128 75 142 Q32 128 22 82 L18 32 Z" fill="{Y}"/><path d="M75 10 L132 32 L128 82 Q118 128 75 142 Z" fill="{O}"/>'),
"coins":svg("A stack of coins",f'<ellipse cx="75" cy="118" rx="54" ry="18" fill="{O}"/><rect x="21" y="96" width="108" height="22" fill="{O}"/><ellipse cx="75" cy="96" rx="54" ry="18" fill="{P}"/><rect x="21" y="70" width="108" height="26" fill="{P}"/><ellipse cx="75" cy="70" rx="54" ry="18" fill="{Y}"/><rect x="21" y="44" width="108" height="26" fill="{Y}"/><ellipse cx="75" cy="44" rx="54" ry="18" fill="#FBE38F"/>'),
"bolt":svg("A lightning bolt for fast crashes",f'<path d="M88 8 L30 86 L70 86 L56 142 L122 58 L80 58 Z" fill="{O}"/><circle cx="34" cy="34" r="16" fill="{P}"/>'),
"check":svg("A checklist",f'<rect x="20" y="14" width="110" height="126" rx="12" fill="{Y}"/><path d="M38 52 L50 64 L70 42" stroke="{O}" stroke-width="10" fill="none" stroke-linecap="round" stroke-linejoin="round"/><rect x="80" y="48" width="34" height="10" rx="5" fill="{K}"/><circle cx="54" cy="100" r="14" fill="{P}"/><rect x="80" y="95" width="34" height="10" rx="5" fill="{K}"/>'),
}
def item(icon,h,p): return f'<div class="item">{ICON[icon]}<div><h3>{h}</h3><p>{p}</p></div></div>'
def write(id,body,notes,cls=""):
    open(f"project/slides/{id}.html","w").write(f'<section id="{id}"{" class=%s"%chr(34)+cls+chr(34) if cls else ""} data-transition="fade">\n{body}\n<aside>{notes}</aside>\n</section>\n')

bars=f'<svg viewBox="0 0 520 440" aria-label="Three tall bars in yellow, orange and pink" style="position:absolute;right:160px;bottom:120px;width:520px;height:440px"><rect x="10" y="200" width="120" height="240" rx="14" fill="{P}"/><rect x="190" y="10" width="120" height="430" rx="14" fill="{O}"/><rect x="370" y="120" width="120" height="320" rx="14" fill="{Y}"/></svg>'
write("cover",nav(0)+'<h1>Insurance that<br>pays for itself</h1><p class="lead" style="max-width:1000px">A trend overlay that cuts the worst loss by about 10pp, funded by a currency sleeve that adds about 1% a year. Rules fixed in advance, scored once on data they had never seen.</p><div class="bar" style="margin-top:56px"></div><p class="lead" style="font-size:28px">Tactical asset allocation proposal · December 2026</p>'+bars,
 "The pitch in one line: a tactical layer that makes bear markets shallower and roughly pays for itself. The rest of the deck shows how we know.")

write("tried",nav(1)+'<h2>Our process: most ideas failed</h2><p class="lead">Every idea had to beat a simple benchmark on data it had never seen. Most did not, which is what makes the survivors credible.</p><div class="grid">'+
 item("cycle","Business-cycle model","Forecast the cycle phase from macro data as first published. It beat a base-rate forecast on 2015–2026, but asset returns did not follow its signal.")+
 item("target","Return and crash forecasts","Predict next-quarter returns and 10% equity falls. Both failed their pass rules. A plain trend benchmark did better.")+
 item("pie","Momentum, value and carry","Tilt between assets on three signals. Strong on US history (IR 0.33), gone in six fresh markets (IR 0.02).")+
 item("trend","Volatility plus trend","Scale risk by volatility, halve it in downtrends. No reliable alpha (p 0.30), but the trend part cut drawdowns sharply.")+'</div>',
 "Holdout score for the cycle model: 1.22 vs 1.45 for the base rate, lower is better. The money test, whether returns differ with the model's downturn risk, failed (p 0.23).")

def step(n,h,p): return f'<div class="step"><p class="num">{n}</p><h3>{h}</h3><p>{p}</p></div>'
write("tested",nav(1)+'<h2>How we tested</h2><p class="lead">Most backtests flatter the model. We set four rules so ours could not.</p><div class="steps">'+
 step("01","Write the rule first","Each test’s design and pass rule was committed to git before any result was seen.")+
 step("02","Use only what was known","Macro data as first published, month by month, so no later revisions leak in.")+
 step("03","Build on one history","US 1973–2014 for building and tuning. Those results are labelled development only.")+
 step("04","Score once on fresh data","2015–2024 and six other markets, each scored a single time and then marked as spent.")+'</div>'
 +'<p class="source">Every result is logged with the code version that produced it. Earlier versions are archived, never overwritten.</p>',
 "Rule 4 is the one that killed most models. The six markets are the UK, Japan, Germany, France, Italy and Canada.")

rows=[("Six combined",35.8,25.8),("Italy",44.1,36.5),("UK",39.2,32.1),("Germany",41.4,35.9),("Japan",41.2,35.8),("France",42.6,37.4),("Canada",35.8,31.6)]
W,H=1040,600; x0=200; sc=640/45
g=[f'<rect x="{x0}" y="8" width="24" height="24" fill="{P}"/><text x="{x0+36}" y="29" font-size="24" fill="#1F1F1F">Strategic mix alone</text>',
   f'<rect x="{x0+330}" y="8" width="24" height="24" fill="{O}"/><text x="{x0+366}" y="29" font-size="24" fill="#1F1F1F">With trend overlay</text>']
y=64
for i,(n,s,t) in enumerate(rows):
    w=" font-weight=\"800\"" if i==0 else ""
    g.append(f'<text x="0" y="{y+44}" font-size="26"{w} fill="#000000">{n}</text>')
    g.append(f'<rect x="{x0}" y="{y+6}" width="{s*sc:.0f}" height="26" fill="{P}"/><text x="{x0+s*sc+12:.0f}" y="{y+28}" font-size="24" fill="#1F1F1F">−{s:.1f}%</text>')
    g.append(f'<rect x="{x0}" y="{y+36}" width="{t*sc:.0f}" height="26" fill="{O}"/><text x="{x0+t*sc+12:.0f}" y="{y+58}" font-size="24" font-weight="800" fill="#000000">−{t:.1f}%</text>')
    if i==0: g.append(f'<line x1="0" y1="{y+76}" x2="{W}" y2="{y+76}" stroke="#000000" stroke-width="2"/>'); y+=10
    y+=74
chart=f'<svg viewBox="0 0 {W} {H}" style="width:{W}px;height:{H}px;flex:none;font-family:Figtree,Arial,sans-serif" aria-label="Worst drawdown by market, 1980 to 2025. Six combined: strategic mix −35.8%, with overlay −25.8%. Italy −44.1% vs −36.5%. UK −39.2% vs −32.1%. Germany −41.4% vs −35.9%. Japan −41.2% vs −35.8%. France −42.6% vs −37.4%. Canada −35.8% vs −31.6%.">{"".join(g)}</svg>'
write("survived",nav(2)+'<h2>The overlay: a 10pp smaller worst loss</h2><div class="split"><div class="side" style="width:520px;flex:none"><p class="big">10pp</p><p class="note"><b>Smaller worst loss</b> across six developed markets combined, 1980–2025, for about 0.6% a year in lost return.</p><p class="note">Every market on its own improved too, and 12 further markets confirmed it: 10.5pp.</p></div>'+chart+'</div><p class="source">Worst drawdown, monthly, net of costs. The combined row is the clean test, scored once; single-market rows are a breakdown run afterwards.</p>',
 "The rule: when an asset’s 12-month trend turns negative, cut it and hold T-bills until the trend turns up. The six markets are a fresh test the rule was never tuned on. Single markets cut less than the combined portfolio, because their bear markets did not all hit at the same time.")

write("use",nav(4)+'<h2>The proposal</h2><p class="lead">Adopt both parts inside the IPS, prove them on paper for a year, then fund them.</p><div class="grid">'+
 item("shield","Adopt the overlay","Cut equities by up to 30pp into T-bills when the 12-month trend turns down. It never adds leverage.")+
 item("coins","Add the currency sleeve","G10 carry and trend at about 2% risk, inside the 3% tracking-error budget.")+
 item("check","Approve the IPS criteria","At least 5pp smaller drawdowns in bear markets, at most 0.75% a year long-run cost, and a set tolerance for calm years.")+
 item("cycle","Track, then fund","Both parts are logged live from November 2026. Review after twelve months before committing capital.")+'</div>'+
 '<p class="source">Expect quiet stretches: in calm years the overlay can cost 2–3% a year, the price of being ready for the next bear market.</p>',
 "The calm-period tolerance is still to be set: 2.0% a year on the original six markets, 2.7% seen on the twelve further markets. The overlay is insurance; judge it on the worst years. The currency sleeve is judged on whether it keeps paying for it.","stone")

ph=[("Expansion",56,51,O),("Late-cycle",25,30,Y),("Recovery",10,10,P),("Recession",9,9,"#000000")]
def phrow(n,a,b,c):
    return (f'<div style="display:flex;align-items:center;gap:24px;margin:0 0 28px"><p style="font-size:28px;margin:0;width:200px;flex:none;font-weight:700">{n}</p>'
            f'<div style="width:{a*7}px;flex:none;height:40px;background:{c}"></div><p style="font-size:28px;margin:0;font-weight:800">{a}%</p>'
            f'<p style="font-size:24px;margin:0 0 0 auto;white-space:nowrap;color:#4A4A4A">in 3 months: {b}%</p></div>')
write("cycle",nav(4)+'<h2>Also kept: a cycle forecaster</h2><p class="lead">It reads the economy better than history’s base rates. It does not predict returns, so it informs the conversation, not the trades.</p><div class="split" style="margin-top:56px"><div style="width:860px;flex:none"><h3 style="margin-bottom:32px">US cycle odds, November 2026</h3>'+
 "".join(phrow(*r) for r in ph)+'</div><div style="display:flex;flex-direction:column;gap:40px">'+
 item("cycle","Real skill","On unseen 2015–2026 data its error score was 1.22 vs 1.45 for base rates (lower is better).")+
 item("target","Not a trade signal","Returns were no different when it saw a high late cycle or recession probability (p 0.23).")+'</div></div>'+
 '<p class="source">Probability of each phase from macro data as first published. Use it in reports, IPS scenarios and as a check on gut feel.</p>',
 "Use cases: a consistent answer to where we are in the cycle for committee notes; framing IPS scenarios, such as late-cycle odds rising from 25% to 30%; a check when the team’s view differs from the data. It should not move the allocation on its own.")


fxrows=[("Strategic mix alone","5.77%","0.55","−35.8%",""),("With trend overlay","5.02%","0.58","−25.8%",""),("Overlay + currency sleeve","5.98%","0.66","−27.9%"," class=\"hi\"")]
tbl='<table class="res"><tr><th>Six markets, 1984–2025</th><th>Return a year</th><th>Sharpe</th><th>Worst drawdown</th></tr>'+"".join(f'<tr{c}><td>{a}</td><td>{b}</td><td>{d}</td><td>{e}</td></tr>' for a,b,d,e,c in fxrows)+'</table>'
write("fx",nav(2)+'<h2>The currency sleeve funds it</h2><div class="split"><div class="side" style="width:520px;flex:none"><p class="big" style="font-size:160px">+1.9%</p><p class="note"><b>A year, net,</b> from G10 currency carry and trend. Scored once on 42 years of data: p&nbsp;0.002.</p><p class="note">Added at about 2% risk, it lifts the Sharpe ratio from 0.55 to 0.66 and keeps most of the drawdown cut.</p></div>'+tbl+'</div><p class="source">Six markets, 1984–2025. Most of the sleeve’s gains came before 2015; it is now tracked live each month.</p>',
 "Currency sleeve: nine G10 currencies against the dollar, half carry (long high-rate, short low-rate), half 12-month trend. Pre-registered and scored once on Jan 1984 to Dec 2025. In months when US stocks fell more than 5%, carry lost 0.77% a month and trend gained 1.06%. The combination check is not a fresh test: both parts were already scored on this data. The calm-period cost limit was raised to 2.0% a year after seeing it.")


write("fxhow",nav(2)+'<h2>How the currency sleeve works</h2><p class="lead">Two simple, well-documented signals across nine G10 currencies, each sized to the same risk.</p><div class="grid">'+
 item("pie","Carry","Own high-interest currencies against low-interest ones. You earn the rate gap while you wait.")+
 item("trend","Trend","Own currencies that have risen over the past year, short those that have fallen.")+
 item("shield","Built-in balance","Carry tends to lose in sell-offs while trend gains. Together they held up when stocks fell more than 5%.")+
 item("check","Small and liquid","About 2% risk through FX forwards in the deepest markets in the world. Costs of 5bp per trade are assumed.")+'</div>',
 "Carry: rank currencies by their interest-rate gap over the dollar, long the top, short the bottom, dollar-neutral. Trend: sign of each currency's 12-month excess return. Each half scaled to 5% ex-ante volatility, then the sleeve held at half size in the portfolio. In the 48 months when US stocks fell more than 5%: carry -0.77% a month, trend +1.06%, combined +0.15%.")

def stepn(n,h,p): return f'<div class="step"><p class="num" style="font-size:96px">{n}</p><h3>{h}</h3><p>{p}</p></div>'
write("robust",nav(3)+'<h2>Robust, not lucky</h2><p class="lead">We tried to break the result. It held.</p><div class="steps">'+
 stepn("10.5pp","Confirmed on new markets","The same overlay on twelve markets it had never seen cut the worst loss by the same amount.")+
 stepn("10/10","Nearby settings pass","Other lookbacks, deeper or lighter cuts and double costs all still meet the IPS limits.")+
 stepn("12/12","Currency variants pay","Other lookbacks, double costs, or any one currency removed: still profitable.")+
 stepn("5/5","Bear markets softened","Every fall of more than 15% since 1984 hurt less with the overlay and sleeve.")+'</div>'+
 '<p class="source">Resampled histories: a drawdown cut of 5pp or more in 85% of them. Two add-ons (faster trend, daily volatility) were tested and not adopted.</p>',
 "Overlay grid: lookback 9, 12 or 15 months, keeping a third, half or two-thirds in a downtrend: drawdown cut 5.4 to 9.1pp, return vs SAA -0.03 to +0.48% a year with the currency sleeve. Currency sleeve variants: 1.4 to 2.1% a year. In 2007-09 the currency sleeve gave back some of the overlay's protection (-27.9% vs -25.8%).")

write("pit",nav(1)+'<h2>No hindsight: data as it was known</h2><p class="lead">Each month, the cycle model sees only the data and answers that existed on that date. Labels are rebuilt recursively, month by month.</p><div class="grid">'+
 item("pen","Data as first published","28 macro series with every revision kept. On each date the model reads the version that was public then, not today’s revised figure.")+
 item("cycle","Labels rebuilt each month","The cycle phase is recomputed from that month’s data. A recession counts only once the NBER had announced it.")+
 item("shield","Only settled answers train","A label is used for training only 24 months later, once it has settled. The model is refitted each January on those.")+
 item("target","Beats base rates in real time","Real-time error 1.15 vs 1.41 for base rates on 1992–2014, and 1.22 vs 1.45 on unseen 2015–2026. Lower is better.")+'</div>'
 +'<p class="source">Vintages from ALFRED (St. Louis Fed). NBER announcement dates as published. OECD cycle dates used only after the 24-month lag.</p>',
 "Why it matters: a model trained on revised data and labels drawn with hindsight looks far better in a backtest than it could have been live. Here the training labels of each refit come from a real-time key built only from vintages known at that date; final, revised labels are used only to score. Two details: the OECD dates have no vintages, so the lag is the guard there; and a GDP base-year mismatch between real-time GDP and potential GDP vintages was found and corrected before the holdout was scored. Holdout: 16% better than base rates (p 0.11) and clearly better than assuming no change (p 0.001); the one-period-ahead hit rate is 47% vs 21%.")

write("inputs",nav(1)+'<h2>What each model reads</h2><p class="lead">Free, public data only. Every series is read as it stood on the decision date.</p><div class="grid">'+
 item("trend","Trend overlay","Monthly stock and government-bond returns for each market, with local cash rates. The signal is each asset’s own 12-month trend. Sources: Ken French, OECD, FRED.")+
 item("coins","Currency sleeve","Nine G10 exchange rates against the dollar and each country’s 3-month interest rate, for carry and 12-month trend. Sources: Federal Reserve, OECD.")+
 item("cycle","Cycle forecaster","10 inputs from about a dozen US series: an activity factor (payrolls, production, income, sales), the unemployment gap, the yield curve, the Baa spread and financial conditions.")+
 item("pie","Inflation model","6 US price and expectation series, plus core inflation in the other six G7 countries to learn shared patterns.")+'</div>'
 +'<p class="source">The next slide lists the 28 macro series behind both models; 4 only mark the answers.</p>',
 "Overlay markets: the UK, Japan, Germany, France, Italy and Canada, plus 12 further developed markets used as a fresh check. Currency sleeve: GBP, JPY, EUR, CHF, CAD, AUD, NZD, SEK, NOK against USD; spot rates from the Fed's H.10 release via FRED, 3-month rates from the OECD via FRED (Japan uses the call rate). No paid data is used anywhere.")

G=[("Economic activity",Y,"Drive the cycle factor",[("PAYEMS","Nonfarm payrolls",1),("INDPRO","Industrial production",1),("W875RX1","Real income ex transfers",1),("CMRMTSPL","Real business sales",1)]),
   ("Labour market",O,"How much slack there is",[("UNRATE","Unemployment rate",1),("NROU","CBO natural unemployment rate",1),("ICSA","Initial jobless claims, weekly",1)]),
   ("Markets and policy",P,"Move the odds of a turn",[("GS10","10-year Treasury yield",0),("TB3MS","3-month T-bill",0),("BAA","Baa corporate yield",0),("FEDFUNDS","Fed funds rate",0),("NFCI","Chicago Fed financial conditions",1)]),
   ("US inflation",Y,"Inflation state and evidence",[("PCEPILFE","Core PCE prices",1),("CPILFESL","Core CPI",1),("CPIAUCSL","Headline CPI",1),("WTISPLC","WTI oil price",0),("MICH","Michigan 1-year expectations",0),("T5YIE","5-year breakeven inflation",0)]),
   ("G7 core inflation",O,"Shared inflation patterns",[("CA · GB · DE","Canada, UK, Germany core CPI",0),("FR · IT · JP","France, Italy, Japan core CPI",0)]),
   ("Answer keys",P,"Mark the answers, never inputs",[("GDPC1","Real GDP",1),("GDPPOT","CBO potential GDP",1),("USREC","NBER recession dates",0),("USARECM","OECD US downturn dates",0)])]
def grp(n,c,sub,rows):
    r="".join(f'<tr><td style="font-weight:800;color:#000;padding:4px 20px 4px 0;white-space:nowrap;font-size:22px">{k}{"<span style=\"color:"+O+"\"> ●</span>" if rev else ""}</td><td style="padding:4px 0;font-size:24px;color:#1F1F1F">{d}</td></tr>' for k,d,rev in rows)
    return f'<div style="border-top:12px solid {c};padding-top:20px"><h3 style="font-size:32px;margin:0 0 10px">{n}</h3><table style="border-collapse:collapse">{r}</table></div>'
write("series",nav(1)+'<h2>The 28 macro series</h2><div style="display:grid;grid-template-columns:repeat(3,1fr);column-gap:72px;row-gap:36px;margin-top:28px">'+"".join(grp(*g) for g in G)+'</div>'
 +f'<p class="source"><span style="color:{O}">●</span> Revised after release: the model reads the version public on each date (ALFRED). All series from FRED; the G7 rows are six OECD series.</p>',
 "13 of the 28 are revised after first release; for those the model reads the vintage that was public on each decision date. The other 15 are market prices, surveys or fixed dates that are never revised. Of the 28, the four answer-key series are never used as evidence: GDP and potential GDP define the output gap in the cycle labels, and the NBER and OECD dates define recessions and downturns. Weekly claims and financial conditions are revised every week, so the model keeps each value's first print.")

MROWS=[("Change in VIX","AAA bonds − Baa bonds","3 months","+4.4%","0.002"),
       ("Inflation direction","Cash − US equities","6 months","+5.5%","0.04"),
       ("Late cycle or recession probability (tentative)","2-year Treasuries − Baa bonds","12 months","+7.2%","0.05"),
       ("Core inflation","Cash − Baa bonds (tracks, same window)","12 months","R² 19%","—")]
mt='<table class="res" style="width:1664px;margin-top:36px"><thead><tr><th>Signal</th><th style="text-align:left">Best asset cross</th><th>Horizon</th><th>Forecast gain vs average</th><th>Luck test p</th></tr></thead><tbody>'+"".join(
  f'<tr{" class=\"hi\"" if i==0 else ""}><td style="padding:18px 0">{a}</td><td style="text-align:left;padding:18px 0 18px 24px">{b}</td><td style="padding:18px 0 18px 24px">{c}</td><td style="padding:18px 0 18px 24px">{d}</td><td style="padding:18px 0 18px 24px">{e}</td></tr>' for i,(a,b,c,d,e) in enumerate(MROWS))+'</tbody></table>'
write("macro",nav(2)+'<h2>What macro signals say about assets</h2><p class="lead">2,976 forecasting tests: 186 asset and sector pairs, four signals, four horizons. Every forecast used only data known at the time, and every winner had to beat the odds of data mining.</p>'+mt+
 '<a href="https://claude.ai/artifact/VbQeHeEUqr4yRtfXXhB4BJ" target="_blank" rel="noopener" style="display:inline-block;align-self:flex-start;margin-top:32px;background:#F7CF46;color:#000;font-weight:800;font-size:28px;padding:18px 32px;border-radius:10px;text-decoration:none">Open the interactive heat map →</a>'+
 '<p class="source">Gain: out-of-sample R² vs the pair’s own average, 2002–2026. Luck test: chance the best of 120 pairs looks this good by chance.</p>',
 "Each pair is A minus B. Change in VIX: when expected volatility jumps, top-rated bonds beat Baa over the next three months (flight to quality); this one survives even a full correction for every signal and horizon tested. Inflation direction: accelerating core inflation predicts equities lagging cash over six months. Late cycle or recession probability (our own real-time cycle model): a rising probability predicts Treasuries beating Baa over a year. Treat this one as tentative: its luck-test p is only 0.05, and the cycle model behind it showed no skill at forecasting downturns three months ahead on 2015–2024 data (AUC 0.47), so the trade may reflect credit and curve pricing rather than a cycle call. Core inflation level predicts nothing; cash minus long credit tracks it over the same 12 months (R² 19%). The best pair per signal was picked after seeing results, and the heat map shows all 186 pairs, four horizons and every measure.")

G_="#3E8A5E"
vb=[("VIX only",4.4,G_),("Cycle probability",-2.4,O),("Both together",2.2,P)]
W2,H2=1040,520; zx=420; sc2=60
g2=[f'<line x1="{zx}" y1="20" x2="{zx}" y2="{H2-40}" stroke="#000000" stroke-width="3"/>',
    f'<text x="{zx}" y="{H2-6}" font-size="22" fill="#4A4A4A" text-anchor="middle">0</text>']
for i,(n,v,c) in enumerate(vb):
    y=40+i*150; w=abs(v)*sc2; x=zx if v>=0 else zx-w
    g2.append(f'<text x="0" y="{y+62}" font-size="30" font-weight="800" fill="#000000">{n}</text>')
    g2.append(f'<rect x="{x:.0f}" y="{y+20}" width="{w:.0f}" height="64" fill="{c}"/>')
    lx=x+w+18 if v>=0 else zx+18
    g2.append(f'<text x="{lx:.0f}" y="{y+64}" font-size="34" font-weight="900" fill="#000000">{f'{v:+.1f}'.replace('-','−')}%</text>')
chart2=f'<svg viewBox="0 0 {W2} {H2}" style="width:{W2}px;height:{H2}px;flex:none;font-family:Figtree,Arial,sans-serif" aria-label="Out-of-sample R squared for AAA minus Baa bonds over 3 months, 2002 to 2026: VIX only +4.4%, cycle probability only −2.4%, both together +2.2%.">{"".join(g2)}</svg>'
write("vixrec",nav(2)+'<h2>Fear moves credit. The cycle model doesn’t.</h2><p class="lead">We pitted the two signals head to head on the same credit trade. Volatility shocks carry all the information, and the two signals are unrelated.</p><div class="split" style="margin-top:40px"><div class="side" style="width:520px;flex:none"><p class="big" style="color:'+G_+';font-size:150px">+4.4%</p><p class="note"><b>Forecast gain from VIX alone</b> on top-rated vs Baa bonds over 3 months, 2002–2026 (p&nbsp;0.0004).</p><p class="note">Adding the cycle probability makes it worse, in both halves of the period. Correlation between the two signals: −0.01.</p></div>'+chart2+'</div>'
 +'<p class="source">Out-of-sample R² against the historical average, forecasts made monthly with data known at the time. AAA minus Baa corporate bonds, 3-month return.</p>',
 "Three competing models, each refitted every month on data known then, scored on 2002–2026. Model A, change in VIX only: +4.4% (Clark-West p 0.0004). Model B, late cycle or recession probability only: −2.4% (p 0.70). Model C, both: +2.2%; against A, the cycle probability adds nothing (p 0.70); against B, VIX adds +4.4% (p 0.0006). In-sample, the cycle probability has a beta of 0.00 with or without VIX. So these are two different risks: VIX picks up short, sharp risk-off shocks that move credit within months; the cycle probability moves slowly and showed up only at 12 months on 2-year Treasuries vs Baa. This follow-up uses the cross and horizon where VIX looked best, so it leans towards VIX; it is an extra analysis, not a new pre-registered test.")

# ---- money slide
import json as _j
_d=_j.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),"data/regime_model")+"/macro_crosses/signal_pnl.json"))
cum=_d["cum"]["combined"]; ks=list(cum)
W3,H3=1000,320; L3,R3,T3,B3=70,20,16,48
vals=[1.0]+[cum[k] for k in ks]; n3=len(vals)
ymax=2.6; ymin=0.8
X=lambda i:L3+i*(W3-L3-R3)/(n3-1); Yv=lambda v:T3+(ymax-v)*(H3-T3-B3)/(ymax-ymin)
g3=[]
for v in (1.0,1.5,2.0,2.5):
    g3.append(f'<line x1="{L3}" x2="{W3-R3}" y1="{Yv(v):.0f}" y2="{Yv(v):.0f}" stroke="{"#000000" if v==1 else "#E2DED8"}" stroke-width="{3 if v==1 else 2}"/>')
    g3.append(f'<text x="{L3-12}" y="{Yv(v)+8:.0f}" font-size="22" fill="#4A4A4A" text-anchor="end">${v*100:.0f}</text>')
for yr in (2006,2010,2014,2018,2022,2026):
    i=0 if yr==2006 else next(j+1 for j,k in enumerate(ks) if k.startswith(str(yr)))
    g3.append(f'<text x="{X(i):.0f}" y="{H3-22}" font-size="22" fill="#4A4A4A" text-anchor="middle">{yr}</text>')
pts=" ".join(f"{X(i):.1f},{Yv(v):.1f}" for i,v in enumerate(vals))
g3.append(f'<polygon points="{X(0):.1f},{Yv(1):.1f} {pts} {X(n3-1):.1f},{Yv(1):.1f}" fill="{Y}" opacity="0.45"/>')
g3.append(f'<polyline points="{pts}" fill="none" stroke="#000000" stroke-width="4" stroke-linejoin="round"/>')
g3.append(f'<circle cx="{X(n3-1):.1f}" cy="{Yv(vals[-1]):.1f}" r="9" fill="{O}"/>')
g3.append(f'<text x="{X(n3-1)-40:.0f}" y="{Yv(vals[-1])+52:.0f}" font-size="30" font-weight="900" text-anchor="end">${vals[-1]*100:.0f}</text>')
chart3=f'<svg viewBox="0 0 {W3} {H3}" style="width:{W3}px;height:{H3}px;flex:none;font-family:Figtree,Arial,sans-serif" aria-label="Growth of $100 in the combined macro-signal strategy, 2006 to 2026, out of sample after costs: ends at ${vals[-1]*100:.0f}.">{"".join(g3)}</svg>'
S=_d["stats"]
rows=[("Change in VIX","AAA − Baa, 3m",S["Change in VIX: AAA − Baa"]),("Inflation direction","Cash − US equities, 6m",S["Inflation direction: cash − US equities"]),("Late cycle or recession probability (tentative)","2y Treasuries − Baa, 12m",S["Recession odds: 2y Treasuries − Baa"])]
tb='<table class="mt" style="border-collapse:collapse;font-size:23px;margin-top:10px;width:1000px"><tr style="border-bottom:3px solid #000"><th style="text-align:left;padding:6px 0">Signal and trade</th><th style="text-align:right">Sharpe</th><th style="text-align:right">Return / yr</th><th style="text-align:right">Up years</th></tr>'+"".join(
 f'<tr style="border-bottom:1px solid #E2DED8"><td style="padding:5px 0"><b>{a}</b> · {b}</td><td style="text-align:right;font-weight:800">{s["raw"]["sharpe"]:.2f}</td><td style="text-align:right">{s["raw"]["ann"]*100:+.1f}%</td><td style="text-align:right">{s["pos_years"]*100:.0f}%</td></tr>' for a,b,s in rows)+'</table>'
cb=S["combined"]
write("money",nav(2)+'<h2>The signals make money out of sample</h2><p class="lead">We traded the heat map’s three strongest predictors exactly as a manager could have: refit each month on data known at the time, positions from the forecast sign, costs deducted.</p><div class="split" style="margin-top:16px;gap:80px"><div class="side" style="width:560px;flex:none"><p class="big" style="color:'+G_+';font-size:180px">'+f'{cb["sharpe"]:.2f}'+'</p><p class="note"><b>Sharpe ratio, three signals combined</b>, 2006–2026, after trading costs.</p><p class="note">'+f'+{cb["ann"]*100:.1f}% a year at {cb["vol"]*100:.0f}% volatility. Positive in {S["combined_pos_years"]*100:.0f}% of years, worst fall {abs(cb["mdd"])*100:.0f}%.'+'</p><p class="note">The signals don’t move together, so combined they beat each one alone.</p></div><div>'+chart3+tb+'</div></div>'
 +'<p class="source">Out of sample, long–short pairs, equal risk, 5% vol target. Pairs picked after seeing the heat map; a live pre-registered test comes next.</p>',
 f"This is the money version of the heat map. For each of the three strongest predictive signals we ran a trading rule exactly as it would have run live: every month, refit the regression on data known at the time (point-in-time macro data, our own real-time late cycle or recession probability), go long or short the pair by the sign of the forecast, hold for the forecast horizon in overlapping slices, and deduct trading costs per leg. Combined at equal risk and scaled to 5% volatility with trailing volatility: Sharpe {cb['sharpe']:.2f}, +{cb['ann']*100:.1f}% a year, {S['combined_pos_years']*100:.0f}% of years positive, worst drawdown {abs(cb['mdd'])*100:.0f}% (2007–08). Be ready for two questions. First, selection: these pairs were chosen after seeing the results, so the Sharpe is optimistic; the reality-check p-values (VIX 0.002, inflation 0.04, cycle probability 0.05) account for that search per signal. Second, the benchmark: always holding the historical average direction of each pair earns a similar Sharpe for the inflation and cycle-probability trades (0.62 and 0.46), so much of their profit is a static tilt; the VIX trade is the pure timing gain (its static version loses money, Sharpe −0.05). The proposal is to run these three live, pre-registered, before allocating capital.")

# ---- tilt slide
_t=_j.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),"data/regime_model")+"/macro_crosses/tilt_test.json"))
PT=_t["portfolio_3_predictive"]
tb_rows=[("Change in VIX","AAA − Baa",_t["dvix: aaa-baa 3m"]),("Inflation direction","Cash − equities",_t["infl_dir: cash-us_eq 6m"]),("Late cycle or recession probability (tentative)","2y UST − Baa",_t["p_rec: ust2-baa 12m"]),("All three","5% vol portfolio",PT)]
GR="#C9C4BC"
W4,H4=1040,500; zx4=330; sc4=700/0.9
g4=[f'<line x1="{zx4}" y1="10" x2="{zx4}" y2="{H4-60}" stroke="#000" stroke-width="3"/>',f'<text x="{zx4}" y="{H4-28}" font-size="22" fill="#4A4A4A" text-anchor="middle">0</text>']
for k,v in ((0.25,"0.25"),(0.5,"0.50"),(0.75,"0.75")):
    xx=zx4+k*sc4; g4.append(f'<line x1="{xx:.0f}" y1="10" x2="{xx:.0f}" y2="{H4-60}" stroke="#E2DED8" stroke-width="2"/><text x="{xx:.0f}" y="{H4-28}" font-size="22" fill="#4A4A4A" text-anchor="middle">{v}</text>')
for i,(a,b,r) in enumerate(tb_rows):
    y=8+i*108; bold=i==3
    g4.append(f'<text x="0" y="{y+34}" font-size="28" font-weight="800">{a}</text><text x="0" y="{y+68}" font-size="22" fill="#4A4A4A">{b}</text>')
    for j,(key,col) in enumerate((("static",GR),("tilt",G_))):
        v=r[key]["sharpe"]; w=abs(v)*sc4; x0=zx4 if v>=0 else zx4-w; yy=y+6+j*44
        g4.append(f'<rect x="{x0:.0f}" y="{yy}" width="{max(w,3):.0f}" height="38" fill="{col}"/>')
        lab=f'{v:.2f}'.replace('-','−')
        g4.append(f'<text x="{(zx4+max(v,0)*sc4)+12:.0f}" y="{yy+30}" font-size="26" font-weight="{900 if key=="tilt" else 600}">{lab}</text>')
chart4=f'<svg viewBox="0 0 {W4} {H4}" style="width:{W4}px;height:{H4}px;flex:none;font-family:Figtree,Arial,sans-serif" aria-label="Sharpe ratio, static versus tilted, out of sample (portfolio from 2006): VIX −0.07 to 0.21; inflation direction 0.62 to 0.78; late cycle or recession probability 0.46 to 0.68; portfolio of all three 0.25 to 0.50.">{"".join(g4)}</svg>'
leg4=f'<div style="display:flex;gap:32px;font-size:24px;margin:0 0 12px 330px"><span><i style="display:inline-block;width:18px;height:18px;border-radius:50%;background:{GR};margin-right:8px"></i>Always hold the usual direction</span><span><i style="display:inline-block;width:18px;height:18px;border-radius:50%;background:{G_};margin-right:8px"></i>Tilt with the signal</span></div>'
write("tilt",nav(2)+'<h2>Timing pays on top of the usual bet</h2><p class="lead">Instead of flipping long and short, each position leans 0–2× in its usual direction as the signal moves. Rules fixed in writing before the test, then run once.</p><div class="split" style="margin-top:28px;gap:72px"><div class="side" style="width:520px;flex:none"><p class="big" style="color:'+G_+';font-size:180px">2×</p><p class="note"><b>Sharpe ratio of the three-signal portfolio</b>: '+f'{PT["static"]["sharpe"]:.2f} → {PT["tilt"]["sharpe"]:.2f}'+', 2006–2026, after costs.</p><p class="note">'+f'The timing gain is statistically clear (t&nbsp;{PT["tilt"]["timing_leg_t"]:.1f}). Tilting on the cycle probability also cut the worst fall from {abs(tb_rows[2][2]["static"]["mdd"])*100:.0f}% to {abs(tb_rows[2][2]["tilt"]["mdd"])*100:.0f}%.'+'</p></div><div>'+leg4+chart4+'</div></div>'
 +'<p class="source">Out of sample, net of costs. Signals refit monthly on data known at the time. Pairs picked after the main study; tilt rules pre-registered.</p>',
 f"The question a sceptic asks: equities usually beat cash anyway, so is the signal doing anything, or are we just collecting the equity premium? This test answers it. We compare always holding each pair's usual direction with leaning into it more or less as the signal moves, between zero and twice the normal size, never switching sides. The rules were written down and committed before the run, and it was scored once. The timing gain over the static position: VIX t {tb_rows[0][2]['tilt']['timing_leg_t']:.1f}, inflation direction t {tb_rows[1][2]['tilt']['timing_leg_t']:.1f}, late cycle or recession probability t {tb_rows[2][2]['tilt']['timing_leg_t']:.1f} (borderline; its extremes-only version t {tb_rows[2][2]['extremes']['timing_leg_t']:.2f}). Core inflation level adds nothing, as the heat map said. Portfolio of the three at 5% volatility: Sharpe {PT['static']['sharpe']:.2f} static, {PT['tilt']['sharpe']:.2f} tilted, timing gain t {PT['tilt']['timing_leg_t']:.1f}. Honest caveat: the pairs themselves were picked after the main study, and the long/short VIX trade on its own still has a higher Sharpe than its tilted version, so our proposal is tilts for inflation and the cycle probability and a small long/short credit overlay for VIX.")

# ---- how it makes money
_q=_j.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),"data/regime_model")+"/macro_crosses/quintiles_top_crosses.json"))
def qm(v,flip=True):
    o=_q[v]; r=o["by_h"][str(o["h_main"])]; s=-1 if flip else 1
    return s*r["all_mean"]*100,[s*x["mean"]*100 for x in r["quintiles"]]
pct=lambda z:f"{z:+.1f}%".replace("-","−")
UP=f'<span style="background:{G_};color:#fff;font-weight:800;font-size:22px;padding:4px 12px;border-radius:6px;white-space:nowrap">Hold up to 2×</span>'
DN=f'<span style="background:{O};color:#fff;font-weight:800;font-size:22px;padding:4px 12px;border-radius:6px;white-space:nowrap">Hold less</span>'
def card(col,title,sig,per,usual,hi_lab,hi,lo_lab,lo,hi_up):
    row=lambda a,b,chip,bold=False:f'<tr style="border-top:1px solid #E2DED8"><td style="padding:12px 0;font-size:24px{";font-weight:800" if bold else ""}">{a}</td><td style="text-align:right;font-size:30px;font-weight:900;padding:0 16px">{b}</td><td style="text-align:right">{chip}</td></tr>'
    return (f'<div style="border-top:14px solid {col};padding-top:18px"><h3 style="font-size:34px;margin:0 0 6px">{title}</h3><p style="font-size:22px;color:#4A4A4A;margin:0 0 14px">{sig}</p>'
            f'<table style="border-collapse:collapse;width:100%">'+row(f"Usual, {per}",pct(usual),'<span style="font-size:22px;color:#4A4A4A">Hold 1×</span>',True)
            +row(hi_lab,pct(hi),UP if hi_up else DN)+row(lo_lab,pct(lo),DN if hi_up else UP)+'</table></div>')
u1,q1=qm("infl_dir"); u2,q2=qm("dvix"); u3,q3=qm("p_rec")
cards=('<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:56px;margin-top:40px">'
 +card(Y,"Equities over cash","Signal: inflation direction (speeding up or slowing?)","6 months",u1,"Inflation slowing most",q1[0],"Inflation speeding up most",q1[4],True)
 +card(O,"Baa over 2y Treasuries","Signal: our real-time late cycle or recession probability (tentative)","12 months",u3,"Probability lowest",q3[0],"Probability highest",q3[4],True)
 +card(P,"Baa over AAA bonds","Signal: has VIX just jumped?","3 months",u2,"VIX fell most",q2[0],"VIX jumped most",q2[4],True)+'</div>')
flow=('<div style="display:flex;gap:18px;align-items:center;margin-top:36px;font-size:23px;font-weight:700;white-space:nowrap">'
 +'<span style="font-weight:900">Every month:</span>'+'<span style="color:#4A4A4A">→</span>'.join(f'<span style="background:#F3F0EB;padding:10px 18px;border-radius:8px">{s}</span>' for s in ["Read data as published","Update forecasts","Resize trades 0–2×","Rebalance, pay costs"])+'</div>')
write("how",nav(2)+'<h2>How it makes money</h2><p class="lead">We always own the trade that usually wins. The signal only decides how much: more when history says it pays best, less when it barely pays.</p>'+cards+flow
 +'<p class="source">Average return in the top and bottom fifth of signal readings vs all months, 1992–2026; same pattern using only data known at the time.</p>',
 f"The mechanism in plain terms. Each trade has a side that usually wins: equities over cash, Baa bonds over 2-year Treasuries, Baa over AAA. We never bet against that side; we change the size. Equities over cash: on average equities beat cash by {u1:.1f}% per six months, but when core inflation is slowing fastest they beat it by {q1[0]:.1f}%, and when it is speeding up fastest by only {q1[4]:.1f}%. So we hold up to twice the normal amount in the first case and much less in the second. Same logic for credit: when our late cycle or recession probability is lowest, Baa beats Treasuries by {q3[0]:.1f}% over the next year; when it is highest, by {q3[4]:.1f}%. And after VIX falls sharply, Baa beats AAA by {q2[0]:.1f}% over three months; after a VIX jump it loses {abs(q2[4]):.1f}%. Being bigger when the payoff is large and smaller when it is small raises the return per unit of risk; that is the Sharpe going from 0.25 to 0.50 on the previous slide. Every step uses only data available at the time: macro data as first published, our real-time late cycle or recession probability, forecasts refit monthly, trading costs deducted.")

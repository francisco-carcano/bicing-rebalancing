# Where should Barcelona's bike vans go at night? Optimising Bicing's rebalancing

![CI](https://github.com/francisco-carcano/bicing-rebalancing/actions/workflows/ci.yml/badge.svg)

**[Open the interactive map →](https://francisco-carcano.github.io/bicing-rebalancing/)**

Riders of Barcelona's shared bikes go downhill more than they come back up, so stations uphill run dry: the share of time a station spends empty correlates 0.72 with its altitude (October 2026). Vans move bikes overnight to compensate. **Which bikes should they move before the 7–10h weekday peak, and how many vans does it take?** I answered it with ten months of open station data and three optimisation models in a chain.

## Answer
- **Hours of van work decide the result.** Three vans at the pace measured for Bicing's trucks cut the morning cost by 5.5% if they work the whole night (0:00–7:00) and by 2.2% if they only work the last two hours.
- **Which bikes are moved matters too.** From the same midnight state, what Bicing did cut it by an estimated 2.7%. Part of that gap may be modelling error (see limitations).
- **Returns diminish.** Eight vans reach 9.1%, fifteen 11.3%, close to the 11.5% of executing the complete plan.
- **The binding shortage is e-bikes, not bikes.** One more e-bike avoids about 219 m of walking-equivalent per morning; one more mechanical bike, about 11 m. No route plan fixes that.

"Cost" is the extra distance riders walk, plus trips they give up, valued in metres.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/vans_dark.png">
  <img alt="Left: map of stations coloured by riders left out per morning without vans, highest in the central and upper districts. Right: change in morning cost by number of vans. Working 0:00-7:00 reaches -5.5% with three vans and -11.3% with fifteen; working 5:00-7:00 reaches -2.2% and -6.7%. What Bicing did is -2.7%." src="docs/figures/vans_light.png">
</picture>

## How it works
| Step | Question | Method |
| --- | --- | --- |
| Costs | How bad is an empty or a full station? | Riders affected × distance to the nearest alternative at that moment, with the share who give up from a published estimate |
| 1 | How many bikes of each type should each station hold at 7:00? | Simulation over 160 real mornings, then Lagrange multipliers on the fleet (duality gap 0.00% on the training mornings) |
| 2 | Which bikes go from where to where? | Transportation problem, solved as a linear programme. Its matrix is totally unimodular, so the solution is integer without asking |
| 3 | What do N vans actually do? | Pickup-and-delivery routing is NP-hard: greedy by value per minute, then reordering of trips |

Fitted on weekday mornings from January to July and September 2026; tested on October. Public holidays and days with a stalled feed are excluded. Van speed and handling times are mid-range assumptions, scaled by one factor so that three vans move 64.5 bikes an hour, the trucks' measured pace.

## What didn't work, and what I changed
- **Measuring how many riders give up.** I looked for displaced riders at neighbouring stations. For full stations the answer should be near +100%, and it came out negative, so I dropped it and used a published walking sensitivity instead ([Kabra, Belavina and Girotra, 2020](https://econpapers.repec.org/RePEc:inm:ormnsc:v:66:y:2020:i:9:p:3803-3824), Paris).
- **Two errors in my own evaluation.** Targets used demand that never happened, and closed stations counted as empty only in my plans. With one van the plan looked worse than doing nothing, which is what gave them away. Both are fixed and tested.
- **The model promises more than it delivers.** With three vans over the whole night it predicts a gain of 110 km and gets 67 km on October mornings. The results above are the achieved ones.

## Limitations
- **No trip data.** Demand is inferred from stock changes every five minutes. When a station has run out, demand is unobserved and filled in from other days (37% of e-bike pickup steps), so levels are uncertain and differences between plans are more reliable.
- **E-bike riders never take a mechanical bike** in the base case. The ideal 7:00 placement still cuts October's cost by 14–18% under the other assumptions tried, but the number of riders left out changes a lot.
- **What Bicing did is observed; every other scenario starts from a simulated 7:00.** The comparison between them is approximate.
- **Truck pace is a lower bound:** only moves of eight or more bikes in five minutes are recognisable as trucks. How many vans work at once (2–4) is also inferred.
- **The walking sensitivity comes from Paris,** flatter than Barcelona. I took it from summaries of the paper. Halving it or raising it by half changes the empty-to-full cost ratio from 1.34 to 0.88; I have not rerun the plans with it.
- **Distances are straight lines,** one October, 16–17 nights.

Full results: [`target_levels.md`](results/target_levels.md), [`redistribution.md`](results/redistribution.md), [`routing.md`](results/routing.md), [`routing_whole_night.md`](results/routing_whole_night.md), [`weights_study.md`](results/weights_study.md).

## Run it
Python 3.11+. Extracting the 7z files needs a `tar` that reads them (built into Windows and macOS; `bsdtar` from libarchive on Linux).

```bash
pip install -e ".[dev]"
pytest                               # no data needed
python src/download_data.py          # about 300 MB from Open Data BCN
python src/build_dataset.py 2026_01_Gener 2026_02_Febrer 2026_03_Marc 2026_04_Abril 2026_05_Maig 2026_06_Juny 2026_07_Juliol 2026_08_Agost 2026_09_Setembre 2026_10_Octubre
python src/day_calendar.py
python src/weights_study.py
python src/target_levels.py          # step 1
python src/redistribution.py         # step 2
python src/routing.py 5              # step 3, vans from 5:00
python src/routing.py 0              # step 3, whole night
python src/export_demo_data.py && python docs/make_chart.py
```

## Data
Bicing station status and information, Ajuntament de Barcelona, [Open Data BCN](https://opendata-ajuntament.barcelona.cat/), CC BY 4.0. Independent project, not affiliated with Bicing.

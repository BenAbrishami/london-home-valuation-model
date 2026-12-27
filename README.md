# London Home Valuation Model

**Question:** how closely can open sold-price data estimate what a North London home will sell for, and when should you not trust the answer?

**Answer:** on 1,571 later sales it had never seen, half of the model's estimates were within 15.4% of the sold price. A simple area median managed 20.2%. The more useful part is that the model can tell which estimates are shaky.

## Results

| | Typical error | Within 10% | Within 20% |
|---|---|---|---|
| Baseline: recent median for the area and property type | 20.2% | 25.8% | 49.8% |
| Model | **15.4%** | **34.6%** | **60.3%** |

The model also gives a range for each home. Sorting the test homes by how wide that range is:

| Confidence | Sales | Typical error | Within 20% |
|---|---|---|---|
| Surest quarter | 393 | 11.8% | 74.0% |
| Second quarter | 393 | 12.9% | 66.9% |
| Third quarter | 392 | 17.9% | 55.6% |
| Least sure quarter | 393 | 22.2% | 44.8% |

77.7% of sales fell inside the model's range. It aims for 80%.

![Typical error by postcode area](results/error_by_area.png)

Tottenham (N17) is the easiest area here at 10%. Finchley Central (N3) and Finsbury Park (N4) are among the hardest, at over 20%.

**In plain terms:** this is good enough to sort homes into "likely fine" and "send someone to look". It is not good enough to value a home alone.

## The data

19,939 standard home sales in Barnet and Haringey, completed between January 2023 and October 2026, from HM Land Registry's Price Paid Data. After cleaning, the model learned from 18,354 sales up to late April 2026 and was tested on the 1,571 after that. The most recent months are incomplete, because sales take time to be registered.

## How it works

1. Keep ordinary sales. Remove transfers, repossessions and records without a postcode.
2. For each home, work out what flats or houses nearby sold for, in the same postcode, then the wider sector, then the whole postcode area.
3. Train a gradient boosting model on those levels, plus property type, tenure, new build and date.
4. Train two more to give a low and a high figure.
5. Test on the latest six months and compare with the baseline.

## Design choices

- **Split by date, not at random.** A random split lets the model learn from sales that happened after the ones it is tested on.
- **A home never sees its own price.** My first version let a home's price leak into its own area average. The ranges then held only 49% of sales instead of 80%, which gave the mistake away. Area averages are now worked out from other sales only.
- **Tuned on older sales.** Settings were chosen on an earlier period, so the results above were not tuned to the test.
- **Typical error, not average error.** A few very expensive homes would distort an average.

## When not to trust it

The data has no floor area, bedrooms, condition, lease length or floor level. Two flats on one road can differ by a lot for those reasons. Detached homes are the worst at 22.9%, because there are few of them and they vary the most.

This is a learning project, not a valuation service.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

You should see `11 passed`. The tests use made-up sales, so no data is needed.

For the real comparison, download either:

- the yearly CSV files from the [Price Paid Data page](https://www.gov.uk/government/statistical-data-sets/price-paid-data-yearly-file), or
- a CSV from the [Price Paid search tool](http://landregistry.data.gov.uk/app/ppd/) for the boroughs you want.

Put them in a `data/` folder, then:

```bash
lhvm data/*.csv --districts Barnet Haringey
```

It prints the tables and saves them with the chart in `reports/`. The files behind the results above are in `results/`.

## Next

- Add floor area from Energy Performance Certificates. I expect this to help most.
- Add more boroughs.
- Bring in what the same home sold for last time.

## Data licence

Contains HM Land Registry data © Crown copyright and database right 2021. This data is licensed under the Open Government Licence v3.0.

Address data in these files is restricted by Royal Mail and Ordnance Survey to personal or non-commercial use, or to showing residential price information. This repository holds summary results only, with no addresses or full postcodes.

## How it was made

The code was drafted with Claude. My part so far is the question, the property knowledge and the choice of what to test. I will update this line as I extend it.

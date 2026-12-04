# EDA summary

Written by `python -m src.eda`. Cleaned data unless the line says raw.

- Bookings: 119,208 after cleaning (119,390 rows in the raw file)
- Canceled: 37.1% after cleaning (37.0% in the raw file)
- By hotel: City Hotel 41.8%, Resort Hotel 27.8%
- Median lead time: 113 days for canceled bookings, 45 days for kept ones
- By lead time: Within a week 9.6%, 1–4 weeks 27.9%, 1–3 months 37.7%, 3–6 months 44.7%, 6–12 months 55.5%, Over a year 67.7%
- By deposit type: Non-refundable 99.4%, No deposit 28.4%, Refundable 22.2%
- By customer type: Individual 40.8%, Contract 31.0%, Individual, linked to another booking 25.5%, Group 10.1%
- By market segment: Groups 61.1%, Online travel agent 36.8%, Offline agent / tour operator 34.3%, Aviation (airlines) 22.1%, Corporate 18.8%, Direct 15.4%, Complimentary (free stay) 12.2%
- Strongest correlations with cancellation: lead time (days booked ahead) +0.29, special requests −0.23, changes to the booking −0.14, earlier bookings canceled +0.11, booked through an agent +0.10
- Parking (raw): 0 of 7,416 bookings that requested a parking space were canceled, so the column is dropped as leakage
- Missing values (raw): company 94.3%, agent 13.7%, country 0.4%, children <0.1%
- Month-by-month charts (seasonality, price) use arrivals in 2016, the only full calendar year in the data (Jul 2015 to Aug 2017)
- Cancellation rate by arrival year (first and last years are partial): City Hotel 44.0% (2015), 40.5% (2016), 42.6% (2017); Resort Hotel 25.7% (2015), 26.5% (2016), 30.8% (2017)

## Figures

- `eda_01_target_balance.png`
- `eda_02_lead_time.png`
- `eda_03_categorical_drivers.png`
- `eda_04_top_countries.png`
- `eda_05_seasonality.png`
- `eda_06_adr.png`
- `eda_07_correlation.png`
- `eda_08_missing_raw.png`
- `eda_09_leakage_check.png`
- `eda_10_parking_leak.png`

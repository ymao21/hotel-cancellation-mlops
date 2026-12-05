# EDA summary

Written by `python -m src.eda`. Cleaned data unless the line says raw.

- Bookings: 85,786 after cleaning (119,390 rows in the raw file)
- Canceled: 27.6% after cleaning (37.0% in the raw file)
- By hotel: City Hotel 30.2%, Resort Hotel 23.6%
- Median lead time: 79 days for canceled bookings, 37 days for kept ones
- By lead time: Within a week 8.5%, 1–4 weeks 25.5%, 1–3 months 32.2%, 3–6 months 35.1%, 6–12 months 40.3%, Over a year 42.7%
- By deposit type: Non-refundable 94.9%, Refundable 28.0%, No deposit 26.8%
- By customer type: Individual 30.1%, Contract 16.4%, Individual, linked to another booking 15.2%, Group 9.9%
- By market segment: Online travel agent 35.3%, Groups 28.2%, Aviation (airlines) 19.9%, Offline agent / tour operator 14.9%, Direct 14.7%, Complimentary (free stay) 12.5%, Corporate 12.1%
- Strongest correlations with cancellation: lead time (days booked ahead) +0.19, booked through an agent +0.13, price per night (ADR) +0.13, special requests −0.12, total guests +0.10
- Parking (raw): 0 of 7,416 bookings that requested a parking space were canceled, so the column is dropped as leakage
- Missing values (raw): company 94.3%, agent 13.7%, country 0.4%, children <0.1%
- Month-by-month charts (seasonality, price) use arrivals in 2016, the only full calendar year in the data (Jul 2015 to Aug 2017)
- Cancellation rate by arrival year (first and last years are partial): City Hotel 22.2% (2015), 29.2% (2016), 34.0% (2017); Resort Hotel 19.2% (2015), 22.0% (2016), 28.4% (2017)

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

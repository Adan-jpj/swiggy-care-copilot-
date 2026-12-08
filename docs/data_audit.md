# Data audit

Raw shape: **(4080, 21)**

Fully duplicated rows: **80**

## Column types

| column               | dtype   |
|:---------------------|:--------|
| order_id             | object  |
| customer_id          | object  |
| order_date           | object  |
| order_hour           | int64   |
| city                 | object  |
| city_tier            | object  |
| cuisine_category     | object  |
| membership_level     | object  |
| payment_mode         | object  |
| weather              | object  |
| items_count          | int64   |
| order_value_inr      | int64   |
| delivery_distance_km | float64 |
| promised_eta_min     | int64   |
| actual_delivery_min  | int64   |
| restaurant_rating    | float64 |
| customer_age         | float64 |
| customer_tenure_days | int64   |
| orders_last_90d      | int64   |
| avg_order_value_inr  | int64   |
| refund_requested     | int64   |

## Missing values

| column               |   missing_count |
|:---------------------|----------------:|
| order_id             |               0 |
| customer_id          |               0 |
| order_date           |               0 |
| order_hour           |               0 |
| city                 |               0 |
| city_tier            |               0 |
| cuisine_category     |               0 |
| membership_level     |               0 |
| payment_mode         |               0 |
| weather              |               0 |
| items_count          |               0 |
| order_value_inr      |               0 |
| delivery_distance_km |               0 |
| promised_eta_min     |               0 |
| actual_delivery_min  |               0 |
| restaurant_rating    |             169 |
| customer_age         |             195 |
| customer_tenure_days |               0 |
| orders_last_90d      |               0 |
| avg_order_value_inr  |               0 |
| refund_requested     |               0 |

## Numeric describe

|                      |   count |       mean |        std |   min |    25% |   50% |   75% |   max |
|:---------------------|--------:|-----------:|-----------:|------:|-------:|------:|------:|------:|
| order_hour           |    4080 |  17.2833   |   3.78039  |  10   |  14    |  18   |  20   |    23 |
| items_count          |    4080 |   3.58922  |   1.58362  |   1   |   2    |   3   |   5   |     9 |
| order_value_inr      |    4080 | 397.344    | 370.4      |  95   | 244.75 | 312   | 430   |  8874 |
| delivery_distance_km |    4080 |   4.13203  |   2.36874  |   0.4 |   2.4  |   3.7 |   5.4 |    14 |
| promised_eta_min     |    4080 |  36.5123   |   9.91718  |  15   |  29    |  35   |  42   |    80 |
| actual_delivery_min  |    4080 |  50.9583   |  18.8397   |  13   |  39    |  49   |  59   |   290 |
| restaurant_rating    |    3911 |   4.08405  |   0.491884 |   2.5 |   3.7  |   4.1 |   4.4 |     5 |
| customer_age         |    3885 |  40.7977   |  13.8887   |  18   |  28    |  41   |  53   |    65 |
| customer_tenure_days |    4080 | 557.574    | 293.422    |   3   | 417.75 | 588   | 755   |  1309 |
| orders_last_90d      |    4080 |  10.913    |   5.77506  |   1   |   5    |  13   |  15   |    22 |
| avg_order_value_inr  |    4080 | 370.72     | 184.174    | 156   | 262    | 298.5 | 355   |   963 |
| refund_requested     |    4080 |   0.106863 |   0.308977 |   0   |   0    |   0   |   0   |     1 |

## Cleaning decisions

- Exact duplicate rows are removed, keeping the first copy; this leaves 4,000 orders.
- `restaurant_rating` and `customer_age` missing values are filled with their respective medians. The median is robust to skew and injected extreme order values, and both fields are continuous numeric measures.
- `is_high_value_order` flags 410 of 4,000 cleaned orders (10.25%) by the IQR rule; they are retained because unusual large orders may be genuine and deleting them would erase operationally important cases.
- Distance bands use edges `[0, 3, 6, 9, 15]` km with labels Short, Medium, Long, Very_long.
- Membership codes are Basic=0, Silver=1, Gold=2. Alphabetical coding would not preserve the real benefit/order ranking and would impose a misleading numeric order.
- Cleaned output: 4,000 rows, zero missing cells, and zero duplicate `order_id` values.
- Scaling is deferred to the modelling pipeline and fitted on the training split only; this prevents test information leaking into fitted scale parameters. Cleaning and segmentation statistics are computed on all rows by assignment design, a known simplification.

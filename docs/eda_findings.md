# EDA findings

## Five-number summaries

| column               |   min |     Q1 |   median |    Q3 |   max |
|:---------------------|------:|-------:|---------:|------:|------:|
| order_value_inr      |  95   | 244.75 |    312   | 430   |  8874 |
| delivery_distance_km |   0.4 |   2.4  |      3.7 |   5.4 |    14 |
| actual_delivery_min  |  13   |  39    |     49   |  59   |   290 |
| restaurant_rating    |   2.5 |   3.7  |      4.1 |   4.4 |     5 |

Most skewed: `order_value_inr`; the injected extreme values create a long upper tail and pull the maximum far above the upper quartile.

## IQR outlier counts

| column               |   outliers |
|:---------------------|-----------:|
| order_value_inr      |        421 |
| delivery_distance_km |        106 |
| actual_delivery_min  |        108 |
| restaurant_rating    |         13 |

## Numeric correlation with refund_requested (absolute-value sorted)


| feature              |   correlation |
|:---------------------|--------------:|
| actual_delivery_min  |    0.334324   |
| restaurant_rating    |   -0.120365   |
| order_hour           |    0.0769163  |
| items_count          |    0.0511569  |
| orders_last_90d      |   -0.03367    |
| avg_order_value_inr  |    0.0333707  |
| delivery_distance_km |    0.0197072  |
| promised_eta_min     |    0.0170142  |
| customer_tenure_days |   -0.0153894  |
| customer_age         |   -0.00618309 |
| order_value_inr      |    0.00040502 |

## Refund rate by segmenting variable


| group_type   | group            |   count |   rate_percent |
|:-------------|:-----------------|--------:|---------------:|
| city_tier    | Metro            |    3242 |       10.0555  |
| city_tier    | Tier-2           |     838 |       13.1265  |
| payment_mode | Card             |     758 |       10.9499  |
| payment_mode | Cash on Delivery |     696 |       12.069   |
| payment_mode | UPI              |    2208 |       10.0091  |
| payment_mode | Wallet           |     418 |       11.4833  |
| weather      | Clear            |    3299 |        9.79085 |
| weather      | Rain             |     781 |       14.4686  |

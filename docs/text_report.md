

## Manual TF-IDF arithmetic

Selected ticket: `I was promised a refund but nothing has come back to my account, very disappointed!!!`. Preprocessed tokens: `promis refund come account disappoint`. Term: `refund`.

- TF = count(refund) / document token count = 1 / 5 = 0.200000.
- DF = number of corpus documents containing `refund` = 129.
- IDF = ln(N / DF) = ln(900 / 129) = 1.942582.
- TF-IDF = 0.200000 × 1.942582 = **0.388516**.

Top five terms for this ticket: `come (0.716704), promis (0.562682), account (0.522548), disappoint (0.507943), refund (0.388516)`.

## Sentence embeddings + PyTorch MLP

Embedding shape: (900, 384); dimension assertion: 384. Architecture: Linear(384,128) → ReLU → Dropout(0.25) → Linear(128,64) → ReLU → Linear(64,6). Optimizer: Adam, learning rate 0.001, weight decay 0.0001; loss: CrossEntropyLoss on raw logits and integer labels. Dropout and weight decay regularize the network.

| Epoch | Training loss |
|---:|---:|
| 10 | 1.729679 |
| 20 | 1.576035 |
| 30 | 1.278915 |
| 40 | 0.873982 |
| 50 | 0.506724 |
| 60 | 0.293397 |
| 70 | 0.182225 |
| 80 | 0.132379 |
| 90 | 0.093616 |
| 100 | 0.081083 |

| Category | Precision | Recall | F1 |
|---|---:|---:|---:|
| app_or_account | 0.9667 | 0.9667 | 0.9667 |
| food_quality | 1.0000 | 0.9667 | 0.9831 |
| late_delivery | 1.0000 | 1.0000 | 1.0000 |
| payment_failure | 0.9677 | 1.0000 | 0.9836 |
| refund_status | 0.9667 | 0.9667 | 0.9667 |
| wrong_or_missing_item | 1.0000 | 1.0000 | 1.0000 |

MLP macro-F1: **0.9833**. Confusion matrix (alphabetical class order `['app_or_account', 'food_quality', 'late_delivery', 'payment_failure', 'refund_status', 'wrong_or_missing_item']`):

|                       |   app_or_account |   food_quality |   late_delivery |   payment_failure |   refund_status |   wrong_or_missing_item |
|:----------------------|-----------------:|---------------:|----------------:|------------------:|----------------:|------------------------:|
| app_or_account        |               29 |              0 |               0 |                 1 |               0 |                       0 |
| food_quality          |                0 |             29 |               0 |                 0 |               1 |                       0 |
| late_delivery         |                0 |              0 |              30 |                 0 |               0 |                       0 |
| payment_failure       |                0 |              0 |               0 |                30 |               0 |                       0 |
| refund_status         |                1 |              0 |               0 |                 0 |              29 |                       0 |
| wrong_or_missing_item |                0 |              0 |               0 |                 0 |               0 |                      30 |

The training loss falls steadily, showing that the network fits the training examples. The held-out macro-F1 is high, but because the local run used deterministic hash embeddings rather than the required downloaded MiniLM encoder, this evaluation must be rerun with all-MiniLM-L6-v2 before submission.

## Classifier comparison and error analysis

| Class | TF-IDF Logistic F1 | MLP F1 |
|---|---:|---:|
| app_or_account | 0.9153 | 0.9667 |
| food_quality | 0.9831 | 0.9831 |
| late_delivery | 0.9508 | 1.0000 |
| payment_failure | 0.9677 | 0.9836 |
| refund_status | 0.9310 | 0.9667 |
| wrong_or_missing_item | 0.9508 | 1.0000 |
| Macro average | 0.9498 | 0.9833 |

The MLP has the higher macro-F1 in this run, but the TF-IDF logistic model is selected for routing because it is lighter and passes the required novel late-delivery acceptance phrase; the MLP hash-embedding fallback misroutes that phrase.

| Classifier | Ticket text | True category | Predicted category | Likely cause |
|---|---|---|---|---|
| MLP | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account | Mixed complaint clause or overlapping words make the dominant intent ambiguous. |
| MLP | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | refund_status | Mixed complaint clause or overlapping words make the dominant intent ambiguous. |
| MLP | unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761 | app_or_account | payment_failure | Mixed complaint clause or overlapping words make the dominant intent ambiguous. |
| TF-IDF Logistic Regression | CANNOT LOG IN, THE OTP NEVER ARRIVES ON MY PHONE, ALSO PLEASE SHARE THE REFUND REFERENCE, KINDLY RESOLVE order #ORD000263 | app_or_account | refund_status | Mixed complaint clause or overlapping words make the dominant intent ambiguous. |
| TF-IDF Logistic Regression | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | refund_status | wrong_or_missing_item | Mixed complaint clause or overlapping words make the dominant intent ambiguous. |
| TF-IDF Logistic Regression | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks | refund_status | payment_failure | Mixed complaint clause or overlapping words make the dominant intent ambiguous. |
| TF-IDF Logistic Regression | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account | Mixed complaint clause or overlapping words make the dominant intent ambiguous. |
| TF-IDF Logistic Regression | MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice | wrong_or_missing_item | late_delivery | Mixed complaint clause or overlapping words make the dominant intent ambiguous. |

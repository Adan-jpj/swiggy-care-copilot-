# Agent report

## Rule table

| Condition | Tool action |
|---|---|
| Empty message | Refuse; no tools |
| Malformed order ID | Refuse; no tools |
| Well-formed unknown ID | Call `get_order_details` once, then refuse |
| Any valid order ID | Get details and delay compensation; also risk prediction when explicitly present in current message |
| Lateness/compensation without ID | Reuse remembered order ID, then get details and compensation |
| Policy question | `search_policy` |
| Memory question | Put key facts or recalled user turn first with `[MEMORY]` source tag |

## Twelve-turn scripted session

### Turn 1
- User: Hi, I am Aarav from Pune.
- Assistant: Hi Aarav! How can I help you today?
- Tools called: none
- Buffer tokens: 16
- Older turns dropped from buffer view: False
- Recalled turns before current user turn: none

### Turn 2
- User: My order ORD000266 was very late.
- Assistant: Tool result: Order ORD000266 was delayed by 104 minutes. Policy P01 provides an INR 100 wallet credit. [P01]
- Tools called: get_order_details, check_delay_compensation, predict_refund_risk
- Buffer tokens: 42
- Older turns dropped from buffer view: False
- Recalled turns before current user turn: turn 1 (cosine=0.1524): Hi, I am Aarav from Pune.

### Turn 3
- User: Will I get any compensation for it?
- Assistant: Tool result: Order ORD000266 was delayed by 104 minutes. Policy P01 provides an INR 100 wallet credit. [P01]
- Tools called: get_order_details, check_delay_compensation, search_policy
- Buffer tokens: 69
- Older turns dropped from buffer view: False
- Recalled turns before current user turn: turn 2 (cosine=0.1132): My order ORD000266 was very late.; turn 1 (cosine=0.0451): Hi, I am Aarav from Pune.

### Turn 4
- User: Also what is the refund timeline for UPI?
- Assistant: ## P02 - Refund Timelines [P02]
- Tools called: search_policy
- Buffer tokens: 85
- Older turns dropped from buffer view: False
- Recalled turns before current user turn: turn 2 (cosine=0.2707): My order ORD000266 was very late.; turn 3 (cosine=0.2178): Will I get any compensation for it?

### Turn 5
- User: Can I use two promo codes next time?
- Assistant: ## P08 - Promo Codes and Discounts [P08]
- Tools called: search_policy
- Buffer tokens: 103
- Older turns dropped from buffer view: False
- Recalled turns before current user turn: turn 2 (cosine=0.2399): My order ORD000266 was very late.; turn 3 (cosine=0.1533): Will I get any compensation for it?

### Turn 6
- User: How do I change my registered mobile number?
- Assistant: ## P09 - Account and Mobile Number Changes [P09]
- Tools called: search_policy
- Buffer tokens: 122
- Older turns dropped from buffer view: False
- Recalled turns before current user turn: turn 5 (cosine=0.2203): Can I use two promo codes next time?; turn 2 (cosine=0.1347): My order ORD000266 was very late.

### Turn 7
- User: Do Gold members get free delivery?
- Assistant: ## P11 - Gold Membership Benefits [P11]
- Tools called: search_policy
- Buffer tokens: 137
- Older turns dropped from buffer view: False
- Recalled turns before current user turn: turn 2 (cosine=0.1921): My order ORD000266 was very late.; turn 3 (cosine=0.1879): Will I get any compensation for it?

### Turn 8
- User: The app freezes on the cart page.
- Assistant: ## P10 - App Problems [P10]
- Tools called: search_policy
- Buffer tokens: 145
- Older turns dropped from buffer view: True
- Recalled turns before current user turn: turn 2 (cosine=0.1882): My order ORD000266 was very late.; turn 7 (cosine=0.1296): Do Gold members get free delivery?

### Turn 9
- User: What is the cancellation fee after the restaurant accepts?
- Assistant: ## P07 - Order Cancellation [P07]
- Tools called: search_policy
- Buffer tokens: 146
- Older turns dropped from buffer view: True
- Recalled turns before current user turn: turn 4 (cosine=0.3241): Also what is the refund timeline for UPI?; turn 7 (cosine=0.3065): Do Gold members get free delivery?

### Turn 10
- User: Is Cash on Delivery allowed for a 2500 rupee order?
- Assistant: ## P06 - Cash on Delivery Rules [P06]
- Tools called: search_policy
- Buffer tokens: 147
- Older turns dropped from buffer view: True
- Recalled turns before current user turn: turn 7 (cosine=0.4200): Do Gold members get free delivery?; turn 9 (cosine=0.2303): What is the cancellation fee after the restaurant accepts?

### Turn 11
- User: Remind me which order I complained about and what is my name?
- Assistant: Key facts: name=Aarav; last_order_id=ORD000266 [MEMORY]
- Tools called: none
- Buffer tokens: 139
- Older turns dropped from buffer view: True
- Recalled turns before current user turn: turn 2 (cosine=0.4922): My order ORD000266 was very late.; turn 3 (cosine=0.1880): Will I get any compensation for it?

### Turn 12
- User: What did I ask earlier about changing my number?
- Assistant: In turn 6, the recalled earlier user turn was: How do I change my registered mobile number? (similarity 0.5552) [MEMORY]
- Tools called: none
- Buffer tokens: 145
- Older turns dropped from buffer view: True
- Recalled turns before current user turn: turn 6 (cosine=0.5552): How do I change my registered mobile number?; turn 11 (cosine=0.3059): Remind me which order I complained about and what is my name?

## Validation behaviour

| Input | Tool calls | Result |
|---|---|---|
| `` | none | Please provide a message so I can help. |
| `Where is ORD00026?` | none | I could not process that order ID. Please check that it contains exactly six digits. |
| `ORD999999 never reached me` | get_order_details | I could not find that order. Please verify the order ID. |

## Eight scenario checks

| # | Message | Tools | Actual delay | Actual INR | Expected | Match |
|---:|---|---|---:|---:|---|---|
| 1 | ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation, predict_refund_risk | 104 | 100 | P01 | True |
| 2 | Order ORD000047 arrived late | get_order_details, check_delay_compensation, predict_refund_risk | 58 | 50 | P01 | True |
| 3 | ORD000009 reached after a long wait | get_order_details, check_delay_compensation, predict_refund_risk | 30 | 50 | P01 | True |
| 4 | ORD000001 was a bit late | get_order_details, check_delay_compensation, predict_refund_risk | 29 | 0 | P01 | True |
| 5 | ORD000002 was fine, just checking the status | get_order_details, check_delay_compensation, predict_refund_risk | 8 | 0 | P01 | True |
| 6 | ORD999999 never reached me | get_order_details | None | None | not found | True |
| 7 | Where is ORD00026? | none | None | None | malformed | True |
| 8 | How long does a card refund take? | search_policy | None | None | P02 | True |


## Single agent or several

- One agent is appropriate because all actions share one order record, one customer conversation, and one policy handbook.
- It keeps validation, routing, tool selection and memory in one transparent control loop.
- Splitting is useful when domains are independently owned or require different permissions.
- It is also useful when independent tasks can run concurrently at high volume.
- A future triage agent would classify ticket text and pass the category onward.
- An order-risk agent would validate order IDs and return order facts plus risk probability.
- A policy-answer agent would retrieve and cite handbook sections; the orchestrator would pass customer facts and tool observations between agents.
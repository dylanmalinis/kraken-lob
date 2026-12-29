# Kraken websocket v2: book channel

What this project relies on from Kraken's public feed at `wss://ws.kraken.com/v2`. No API key is
needed.

Kraken's documentation:

- [Book channel](https://docs.kraken.com/api/docs/websocket-v2/book)
- [Book checksum guide](https://docs.kraken.com/exchange/guides/websockets/book-checksum-v2.md)
- [Ping](https://docs.kraken.com/api/docs/websocket-v2/ping)

## Subscribing

```json
{"method": "subscribe", "params": {"channel": "book", "symbol": ["BTC/USD", "ETH/USD"], "depth": 10}}
```

- Allowed depths are 10, 25, 100, 500 and 1000. The default is 10.
- Kraken replies with one acknowledgement per symbol, then one `snapshot` per symbol, then
  `update` messages.
- A book message has `channel: "book"`, a `type`, and
  `data: [{symbol, bids: [{price, qty}], asks: [{price, qty}], checksum, timestamp}]`.
- In an update, `bids` and `asks` hold only the levels that changed. Either can be empty.
- Timestamps are RFC3339 with microseconds, for example `2023-10-06T17:35:55.440295Z`.

## Getting a new snapshot

Kraken's documentation does not describe how to recover from a checksum mismatch. This project
unsubscribes from the symbol, waits for the acknowledgement, and subscribes again, which brings a new
snapshot:

```json
{"method": "unsubscribe", "params": {"channel": "book", "symbol": ["BTC/USD"], "depth": 10}}
```

The acknowledgement has `method: "unsubscribe"`, `success`, and a `result` with the `symbol`. There is
one per symbol. When `success` is false, `error` holds the reason.

## Maintaining the book

- Process updates in order, and apply every level in a message before computing the checksum.
- A level with `qty` 0 is removed.
- One update can change the same price more than once. The last change wins.
- Truncate each side to the subscribed depth after every update. Kraken does not send `qty` 0 for
  levels that drop out of range.

## Precision

Prices and quantities arrive as JSON numbers with their trailing zeros, for example
`{"price":1814.50,"qty":1.00000000}`. The checksum needs those digits, so parse with `Decimal`:

```python
obj = json.loads(text, parse_float=Decimal)
```

## Checksum

1. Take the top 10 asks from lowest to highest price. For each level, append the price and then the
   quantity, both without the decimal point and leading zeros.
2. Do the same for the top 10 bids, from highest to lowest price.
3. Compute `zlib.crc32((asks_string + bids_string).encode())` and compare it with the message's
   `checksum`.

- The checksum covers 10 levels per side whatever the subscribed depth.
- Price `45285.2` with quantity `0.00100000` becomes `"452852"` + `"100000"`.
- `str(Decimal("0.00000001"))` returns `"1E-8"`. Use `format(d, "f")`.
- The sample snapshot in Kraken's guide has checksum `3310070434`. It writes prices and quantities
  as strings and has no `timestamp` field.

## Ping

Send `{"method": "ping"}` about every 30 seconds, with an optional integer `req_id`. The reply is
`{"method": "pong", "time_in": "...", "time_out": "..."}`, with `req_id` echoed if one was sent.
This is separate from the websocket protocol's own ping frames.

## The live feed

Observed in a 10-minute recording of BTC/USD and ETH/USD at depth 10 on 2026-11-16:

- The first message is a `status` message. More arrive during the session (61 in total), so a
  client must accept them at any time.
- A `heartbeat` arrives about once a second (598 in total).
- There were 141,900 messages, an average of 236 per second.

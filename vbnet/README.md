# TicketTriage (VB.NET)

A .NET 8 job written in VB.NET that reads unclassified support messages from SQL Server, asks the model service for an intent, and writes intent, confidence and a needs-review flag back.

- Messages go to `POST /predict/batch` in groups of up to 100. A busy or restarting service is retried with a wait, and a reply with the wrong number of answers is refused, so an answer never lands on the wrong ticket.
- Each batch is saved in one transaction with parameterised SQL, and only rows that still have no intent are updated, so a second run changes nothing.
- A blank message is not sent. It goes to the `dbo.review_queue` view with the low confidence ones.

## Run it

```powershell
# the model service, from the repository root
python -m uvicorn backend.app.main:app --port 8000
# create the table and sample rows (vbnet/schema.sql), then:
$env:TRIAGE_SQL = "Server=localhost;Database=triage;Integrated Security=True;TrustServerCertificate=True"
dotnet run --project vbnet/TicketTriage
```

## How it was checked

```powershell
dotnet test vbnet/TicketTriage.Tests   # batching, retries, short replies, nothing saved when the service is down
```

It was also run end to end against SQL Server 2022 in a container and the real ONNX model served locally, on the made-up rows in `schema.sql`. A second run classified nothing:

```
8 tickets classified
0 tickets classified
id | body                                       | intent               | confidence | needs_review
 1 | where is the new card you sent me          | card_arrival         | 1.00       | 0
 2 | my card was swallowed by the cash machine  | card_swallowed       | .99        | 0
 3 | why was I charged a fee for this transfer  | transfer_fee_charged | 1.00       | 0
 4 | how do I change my PIN                     | change_pin           | 1.00       | 0
 5 | I think someone else used my card          | compromised_card     | 1.00       | 0
 6 |                                            | none                 | .00        | 1
 7 | my top up has not shown in my balance      | pending_top_up       | .73        | 1
 8 | purple elephants enjoy quiet afternoons    | getting_virtual_card | .15        | 1
```

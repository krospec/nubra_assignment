# Nubra Planner Python Client

Install the standalone client with `pip install ./client`.

```python
from nubra_client import PlannerClient

with PlannerClient("http://localhost:8000") as client:
    result = client.plan("A broker wants to provide API access to retail clients.")
    print(result.plan)
```

Use `AsyncPlannerClient` as an async context manager for asynchronous applications.
Both clients return typed Pydantic responses and retry only HTTP 429, 502, 503, and
504 responses. Budget errors and transport failures are raised without retrying.

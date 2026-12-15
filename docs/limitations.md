# Limitations

Known limits of this project, stated as they are. The README summarizes them.

## Code taken unchanged from Google's codelab

`agent_payments/ucp_client.py` and `agent_payments/ap2_handler.py` come from Google's
codelab "Secure Agent Commerce with AP2 and UCP" and are kept unchanged on purpose, so
that what the protocols do is the codelab's work, not ours. The codelab built a cinema
agent, and two identifiers in these files still say so:

| File | Identifier | Where it appears |
|---|---|---|
| `ucp_client.py` | `PLATFORM_PROFILE = "https://cineagent.example/.well-known/ucp"` | Sent to the store in the metadata of every UCP request |
| `ap2_handler.py` | signing key id `"cineagent-user-key"` | In the header of the mandates the agent signs |

They are names only: the mock stores do not check them, and the user never sees them
in the chat. Everything written for this project (stores, tools, agent, tests) uses
e-commerce terms.

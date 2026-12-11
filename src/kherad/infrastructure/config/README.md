# Configuration

What is configured, in one place, so the modules that do the work hold behaviour
and not addresses, names and defaults.

| File | Holds |
| --- | --- |
| `defaults.yaml` | every external service's label, addresses and credential variable *names*; the retrieval routes and databases; the model providers and catalogue; the default of every runtime setting. No secret. |
| `models.py` | the schema `defaults.yaml` is validated against: frozen, unknown keys refused, closed sets taken from `domain/services.py` |
| `loader.py` | `config()`: reads and validates the file once; `ConfigError` names what is wrong |
| `settings.py` | `settings()`: the environment over the defaults, typed; `credential()` for a secret by its variable's name. The only reader of `os.environ` |

Three kinds of value, three homes. A **closed set** the code is written against
(a route, a database, a service) is an enum in `domain/services.py`. What is
**known about** each member, or may differ between deployments, is in
`defaults.yaml`. A **secret** is in the environment, and the file names its
variable. A threshold whose reason is the algorithm's (`MAX_BYTES`, a regex,
how a response is parsed) is a named constant beside the code that needs it.

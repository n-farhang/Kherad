"""What is configured is in one validated file, read one way; code holds behaviour.

* **The file.** ``infrastructure/config/defaults.yaml`` describes every member
  of the closed sets the domain declares -- routes, databases, services,
  providers -- and nothing else; a file that does not is refused by name.
* **The environment.** ``settings()`` is the environment over the file's
  defaults. A value that does not fit is an error naming its variable.
* **One place.** ``os.environ``, a web address and a route's name each appear
  in exactly one module, and the registries the rest of the code reads are
  views of the file.
"""
from __future__ import annotations

import ast
import copy
import inspect
import re
import unittest
from collections.abc import Iterator
from pathlib import Path
from unittest import mock

import yaml

from kherad.domain.model_slots import PROVIDERS
from kherad.domain.services import ExternalService, RetrievalRoute, RouteAccess, SearchSource
from kherad.infrastructure.config import ConfigError, config, credential, local_endpoint, planner_endpoint, settings
from kherad.infrastructure.config.loader import DEFAULTS, parse

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src" / "kherad"
SETTINGS = PACKAGE / "infrastructure" / "config" / "settings.py"
SERVICES = PACKAGE / "domain" / "services.py"
ADDRESS = re.compile(r"https?://[A-Za-z0-9]")


def _document() -> dict:
    return yaml.safe_load(DEFAULTS.read_text(encoding="utf-8"))


def _refused(change) -> str:
    """The error ``parse`` raises for the real file with ``change`` applied to it."""
    document = copy.deepcopy(_document())
    change(document)
    try:
        parse(yaml.safe_dump(document, sort_keys=False), "test.yaml")
    except ConfigError as exc:
        return str(exc)
    raise AssertionError("the changed file was accepted")


def _literals(path: Path) -> Iterator[tuple[int, str]]:
    """Every string a module writes out; a docstring is documentation, not a value."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docstrings = {id(node.body[0].value) for node in ast.walk(tree)
                  if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                  and node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            yield node.lineno, node.value


def _environment(**values: str):
    """Only these variables, so a test reads the same on a machine with a full ``.env``."""
    return mock.patch.dict("os.environ", values, clear=True)


class TheFile(unittest.TestCase):
    def test_it_describes_every_member_of_every_closed_set(self):
        loaded = config()
        self.assertEqual(list(loaded.fulltext.routes), list(RetrievalRoute))
        self.assertEqual(list(loaded.search.sources), list(SearchSource))
        self.assertEqual(set(loaded.services), set(ExternalService))
        self.assertEqual(tuple(loaded.llm.providers), PROVIDERS)

    def test_a_route_or_database_names_a_service_that_has_what_the_code_asks_of_it(self):
        loaded = config()
        asked = {ExternalService.NCBI_EUTILS: ("esearch", "esummary", "efetch"),
                 ExternalService.EUROPE_PMC: ("search", "fulltext"),
                 ExternalService.OPENALEX: ("works", "work_by_doi"),
                 ExternalService.CROSSREF: ("works", "work"),
                 ExternalService.SEMANTIC_SCHOLAR: ("search",), ExternalService.IEEE_XPLORE: ("search",),
                 ExternalService.ARXIV: ("search", "pdf"),
                 ExternalService.ELSEVIER: ("scopus_search", "article_by_doi"),
                 ExternalService.SPRINGER_NATURE: ("openaccess_jats",), ExternalService.WILEY: ("tdm_article",),
                 ExternalService.CORE: ("search",), ExternalService.UNPAYWALL: ("work",),
                 ExternalService.CLINICALTRIALS_GOV: ("study",)}
        self.assertEqual(set(asked), set(ExternalService))
        for service, names in asked.items():
            with self.subTest(service=service.value):
                self.assertEqual(sorted(loaded.service(service).endpoints), sorted(names),
                                 "an address nothing calls, or one the code calls that the file lacks")
        source = "\n".join(path.read_text(encoding="utf-8") for path in PACKAGE.rglob("*.py"))
        for name in {name for names in asked.values() for name in names}:
            self.assertRegex(source, rf'endpoint\("{name}"|search_endpoint = "{name}"', f"nothing calls the endpoint {name!r}")

    def test_an_address_is_filled_exactly(self):
        europe_pmc = config().service(ExternalService.EUROPE_PMC)
        self.assertTrue(europe_pmc.endpoint("fulltext", pmcid="PMC1").endswith("/PMC1/fullTextXML"))
        for call in (lambda: europe_pmc.endpoint("fulltext"), lambda: europe_pmc.endpoint("search", pmcid="x"),
                     lambda: europe_pmc.endpoint("no_such")):
            with self.assertRaises(KeyError):
                call()

    def test_open_access_is_tried_before_a_licence_and_a_licensed_route_needs_the_deployments_key(self):
        routes = config().fulltext.routes
        kinds = [route.access for route in routes.values()]
        self.assertEqual(kinds, sorted(kinds, key=[RouteAccess.SUPPLIED, RouteAccess.OPEN, RouteAccess.LICENSED].index))
        for name, route in routes.items():
            if route.access is RouteAccess.LICENSED:
                self.assertTrue(route.credential, name)


class ARefusedFile(unittest.TestCase):
    def test_what_is_wrong_is_named(self):
        def unknown_key(d): d["http"]["retries"] = 3
        def missing_route(d): del d["fulltext"]["routes"]["core_oa"]
        def unknown_route(d): d["fulltext"]["routes"]["sci_hub"] = {"label": "x", "access": "open", "service": "core"}
        def licence_without_key(d): del d["fulltext"]["routes"]["wiley_tdm"]["credential"]
        def value_for_a_name(d): d["fulltext"]["routes"]["core_oa"]["credential"] = "abc123def"
        def not_an_address(d): d["services"]["core"]["endpoints"]["search"] = "api.core.ac.uk/v3"
        def provider_out_of_order(d): d["llm"]["providers"] = dict(reversed(list(d["llm"]["providers"].items())))
        def model_of_no_provider(d): d["llm"]["catalogue"][0]["provider"] = "nobody"
        def limit_out_of_bounds(d): d["runtime"]["agentic"]["max_turns"] = 500
        def live_without_service(d): del d["search"]["sources"]["pubmed"]["service"]
        def import_only_without_reason(d): del d["search"]["sources"]["embase"]["reason"]
        for change, expected in ((unknown_key, "http.retries"), (missing_route, "core_oa"), (unknown_route, "sci_hub"),
                                 (licence_without_key, "credential"), (value_for_a_name, "NAME of an environment variable"),
                                 (not_an_address, "not a web address"), (provider_out_of_order, "in that order"),
                                 (model_of_no_provider, "nobody"), (limit_out_of_bounds, "runtime.agentic.max_turns"),
                                 (live_without_service, "names its service"), (import_only_without_reason, "says why")):
            with self.subTest(change=change.__name__):
                message = _refused(change)
                self.assertIn("test.yaml", message)
                self.assertIn(expected, message)

    def test_a_secret_is_never_in_the_file(self):
        self.assertIn("looks like a credential", _refused(lambda d: d["http"].update(user_agent="Bearer abcdefgh12345678")))
        with self.assertRaises(ConfigError):
            parse("http: [unclosed", "test.yaml")
        with self.assertRaises(ConfigError):
            parse("- a\n- b\n", "test.yaml")
        names = [route.credential for route in config().fulltext.routes.values() if route.credential]
        names += [variable for service in config().services.values() for variable in service.credentials.values()]
        names += [entry.key_env for entry in config().llm.providers.values() if entry.key_env]
        for name in names:
            self.assertRegex(name, r"^[A-Z][A-Z0-9_]*$")


class TheEnvironment(unittest.TestCase):
    def test_with_nothing_set_every_value_is_the_files_default(self):
        defaults = config().runtime
        with _environment():
            chosen = settings()
            self.assertEqual((chosen.fulltext.network, chosen.search.automated, chosen.agentic.enabled),
                             (defaults.fulltext.network, defaults.search.automated, defaults.agentic.enabled))
            self.assertEqual(chosen.agentic.max_turns, defaults.agentic.max_turns)
            self.assertEqual(chosen.vision.max_pages, defaults.vision.max_pages)
            self.assertEqual(chosen.fulltext.eligibility_max_chars, defaults.fulltext.eligibility_max_chars)
            self.assertEqual(chosen.paths.data_dir, defaults.paths.data_dir)
            self.assertIsNone(chosen.ocr.backend)
            self.assertEqual(planner_endpoint().temperature, defaults.planner.temperature)

    def test_the_environment_wins(self):
        with _environment(KHERAD_AGENTIC="1", KHERAD_AGENTIC_MAX_TURNS="12", KHERAD_AUTOMATED_SEARCH="0",
                          KHERAD_VISION_MAX_PAGES="0", KHERAD_ELIGIBILITY_MAX_CHARS="5", KHERAD_OCR=" paddle ",
                          KHERAD_DATA_DIR="/srv/reviews"):
            chosen = settings()
            self.assertTrue(chosen.agentic.enabled)
            self.assertEqual(chosen.agentic.max_turns, 12)
            self.assertFalse(chosen.search.automated)
            self.assertEqual(chosen.vision.max_pages, 1, "never fewer than one page")
            self.assertEqual(chosen.fulltext.eligibility_max_chars, config().runtime.fulltext.eligibility_min_chars)
            self.assertEqual(chosen.ocr.backend, "paddle")
            self.assertEqual(chosen.paths.data_dir, "/srv/reviews")

    def test_a_value_that_does_not_fit_is_refused_by_the_name_of_its_variable(self):
        for name, value in (("KHERAD_AGENTIC", "true"), ("KHERAD_FULLTEXT_NETWORK", "yes"),
                            ("KHERAD_AGENTIC_MAX_TURNS", "many"), ("KHERAD_AGENTIC_TEMPERATURE", "warm"),
                            ("KHERAD_VISION_MAX_PAGES", "12 pages"), ("KHERAD_EXTERNAL_CONCURRENCY", "1.5")):
            with self.subTest(variable=name), _environment(**{name: value}), self.assertRaises(ConfigError) as refused:
                settings()
            self.assertIn(name, str(refused.exception))
            self.assertIsInstance(refused.exception, ValueError)
        for name, call in (("KHERAD_LLM_MAX_OUTPUT_TOKENS", local_endpoint), ("KHERAD_LLM_EXTRA_BODY", local_endpoint),
                           ("KHERAD_LLM_REASONING_EFFORT", local_endpoint), ("KHERAD_PLANNER_TIMEOUT", planner_endpoint)):
            with self.subTest(variable=name), _environment(**{name: "[not right"}), self.assertRaises(ConfigError) as refused:
                call()
            self.assertIn(name, str(refused.exception))

    def test_a_contact_address_for_unpaywall_allows_the_network(self):
        with _environment(UNPAYWALL_EMAIL="reviewer@example.org"):
            self.assertTrue(settings().fulltext.network)
        with _environment(KHERAD_FULLTEXT_NETWORK="0"):
            self.assertFalse(settings().fulltext.network)

    def test_a_credential_is_read_by_the_name_the_file_gives_and_a_blank_one_is_absent(self):
        variable = config().fulltext.routes[RetrievalRoute.SPRINGER_OA].credential
        with _environment(**{variable: "  key  "}):
            self.assertEqual(credential(variable), "key")
        with _environment(**{variable: "   "}):
            self.assertIsNone(credential(variable))
        self.assertIsNone(credential(None))

    def test_the_local_endpoint_honours_the_openai_variables_only_where_its_own_are_unset(self):
        with _environment(OPENAI_MODEL="m", OPENAI_BASE_URL="http://x/v1", OPENAI_API_KEY="k"):
            local = local_endpoint()
            self.assertEqual((local.model, local.base_url, local.api_key), ("m", "http://x/v1", "k"))
            self.assertEqual((local.own_model, local.own_base_url), (None, None))
        with _environment(KHERAD_LLM_MODEL="own", OPENAI_MODEL="m", KHERAD_VISION_LLM_MODEL="seer"):
            self.assertEqual(local_endpoint().model, "own")
            self.assertEqual(local_endpoint("KHERAD_VISION").model, "seer")


class OnePlace(unittest.TestCase):
    def test_only_the_settings_module_reads_the_environment(self):
        for path in sorted(PACKAGE.rglob("*.py")):
            if path == SETTINGS:
                continue
            with self.subTest(module=path.relative_to(PACKAGE).as_posix()):
                self.assertNotRegex(path.read_text(encoding="utf-8"), r"os\.environ|os\.getenv|\bgetenv\(|\benviron\b",
                                    "read a setting through settings() and a secret through credential()")

    def test_a_request_is_made_with_the_one_session_and_the_configured_timeouts(self):
        """Every website is told who is asking, the same way, and waited on for as long as the configuration says."""
        web = PACKAGE / "infrastructure" / "web.py"
        for path in sorted(PACKAGE.rglob("*.py")):
            if path == web:
                continue
            source = path.read_text(encoding="utf-8")
            with self.subTest(module=path.relative_to(PACKAGE).as_posix()):
                self.assertNotRegex(source, r"requests\.Session\(\)", "make a session with infrastructure.web.session()")
                self.assertNotRegex(source, r"timeout=\(\d", "a request's timeout is config().http.timeout")
        from kherad.agents.fulltext.routes import EuropePmcRoute
        from kherad.agents.search.adapters import PubMedAdapter
        for made in (EuropePmcRoute().session, PubMedAdapter().session):
            self.assertEqual(made.headers["User-Agent"], config().http.user_agent)

    def test_no_web_address_is_written_in_code(self):
        """A service's address is in the configuration; the DOI and PubMed resolvers are the domain's constants."""
        for path in sorted(PACKAGE.rglob("*.py")):
            if path == SERVICES:
                continue
            for line, value in _literals(path):
                with self.subTest(string=f"{path.relative_to(PACKAGE).as_posix()}:{line}"):
                    self.assertNotRegex(value, ADDRESS, "an address belongs in config/defaults.yaml")

    def test_a_route_or_database_is_named_only_where_the_closed_set_is_declared(self):
        routes = {route.value for route in RetrievalRoute}
        for path in sorted(PACKAGE.rglob("*.py")):
            if path == SERVICES:
                continue
            for line, value in _literals(path):
                with self.subTest(string=f"{path.relative_to(PACKAGE).as_posix()}:{line}"):
                    self.assertNotIn(value, routes, "name a route by its RetrievalRoute member")

    def test_code_branches_on_a_closed_set_by_its_member_never_its_spelling(self):
        """``provider == ModelProvider.OPENAI``, never ``provider == "openai"``: a typo in a string is a branch never taken.

        Comparisons only. The same words also name a request parameter an API
        defines (``"db": "pubmed"``) or an identifier's namespace (``{"openalex": id}``),
        which are not the closed set and stay as the API spells them.
        """
        from kherad.domain.model_slots import ModelProvider
        spelled = {member.value for members in (ModelProvider, RetrievalRoute, SearchSource, ExternalService)
                   for member in members}
        declared = {SERVICES, PACKAGE / "domain" / "model_slots.py"}
        for path in sorted(PACKAGE.rglob("*.py")):
            if path in declared:
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if not isinstance(node, ast.Compare):
                    continue
                operands = [node.left, *node.comparators]
                operands += [item for operand in operands if isinstance(operand, (ast.Tuple, ast.List, ast.Set))
                             for item in operand.elts]
                for operand in operands:
                    if isinstance(operand, ast.Constant) and operand.value in spelled:
                        with self.subTest(at=f"{path.relative_to(PACKAGE).as_posix()}:{node.lineno}"):
                            self.fail(f"compared with {operand.value!r}: use its enum member")

    def test_every_route_and_database_has_exactly_one_implementation(self):
        from kherad.agents.fulltext import routes as route_module
        from kherad.agents.search import adapters
        routes = [cls.route for _, cls in inspect.getmembers(route_module, inspect.isclass)
                  if cls.__module__ == route_module.__name__ and isinstance(getattr(cls, "route", None), RetrievalRoute)]
        self.assertEqual(sorted(routes), sorted(RetrievalRoute))
        sources = [cls.source for _, cls in inspect.getmembers(adapters, inspect.isclass)
                   if cls.__module__ == adapters.__name__ and isinstance(getattr(cls, "source", None), SearchSource)]
        self.assertEqual(sorted(sources), sorted(SearchSource))
        for _, cls in inspect.getmembers(adapters, inspect.isclass):
            if isinstance(getattr(cls, "source", None), SearchSource):
                self.assertEqual(cls.name, cls.source.value)

    def test_the_registries_the_code_reads_are_views_of_the_file(self):
        from kherad.agents.search.adapters import SOURCES
        from kherad.application.agentic.capabilities import OA_ROUTES, SUPPLIED
        from kherad.infrastructure.env import CREDENTIALS, retrieval_routes_available
        from kherad.infrastructure.providers import CATALOGUE, PROVIDER_SPECS
        loaded = config()
        self.assertEqual({name: meta["label"] for name, meta in SOURCES.items()},
                         {name.value: source.label for name, source in loaded.search.sources.items()})
        self.assertEqual({name: spec.base_url for name, spec in PROVIDER_SPECS.items()},
                         {name: entry.base_url for name, entry in loaded.llm.providers.items()})
        self.assertEqual([(c.provider, c.model) for c in CATALOGUE], [(e.provider, e.model) for e in loaded.llm.catalogue])
        self.assertEqual([name for name, _, _ in CREDENTIALS], [entry.name for entry in loaded.credentials])
        self.assertEqual(OA_ROUTES, {name.value for name, route in loaded.fulltext.routes.items()
                                     if route.access is not RouteAccess.LICENSED})
        self.assertEqual(SUPPLIED, RetrievalRoute.SUPPLIED_ARTIFACT)
        with _environment():
            self.assertEqual(retrieval_routes_available(),
                             {route.value: route is RetrievalRoute.SUPPLIED_ARTIFACT for route in RetrievalRoute})
        with _environment(KHERAD_FULLTEXT_NETWORK="1", ELSEVIER_API_KEY="k"):
            available = retrieval_routes_available()
            self.assertEqual({name for name, on in available.items() if on},
                             {"supplied_artifact", "europe_pmc_oa", "pmc_oa", "arxiv_oa", "openalex_oa", "elsevier_api"})

    def test_the_page_is_told_a_routes_label_and_keeps_no_copy(self):
        """The workspace answers with each route's label beside its availability; the page shows what it is told."""
        from kherad.application.service.config import credentials
        with _environment():
            answer = credentials(None)
        self.assertEqual(answer["route_labels"],
                         {name.value: route.label for name, route in config().fulltext.routes.items()})
        self.assertEqual(set(answer["route_labels"]), set(answer["retrieval_routes"]))
        page = (ROOT / "ui" / "js" / "pages" / "stages.js").read_text(encoding="utf-8")
        self.assertIn("c.route_labels", page)
        for route in config().fulltext.routes.values():
            self.assertNotIn(f'"{route.label}"', page, "a label written in the page is a second copy of the configuration")

    def test_the_pages_fallback_provider_list_is_the_domains(self):
        """The model picker warns before an external model is chosen, even before the catalogue arrives.

        So it keeps its own list of the external providers, for that moment only;
        once the workspace answers, the catalogue's list is used. The fallback is
        a copy, kept on purpose -- without it the warning would not be shown on
        a page whose catalogue request failed -- and it must be the same copy.
        """
        from kherad.domain.model_slots import LOCAL, PROVIDERS
        page = (ROOT / "ui" / "js" / "components" / "model_picker.js").read_text(encoding="utf-8")
        local = re.search(r'const LOCAL_PROVIDER = "([^"]+)";', page)
        external = re.search(r"const EXTERNAL_PROVIDERS = \[([^\]]*)\];", page)
        self.assertIsNotNone(local)
        self.assertIsNotNone(external)
        self.assertEqual(local.group(1), LOCAL)
        self.assertEqual(re.findall(r'"([^"]+)"', external.group(1)), [p for p in PROVIDERS if p != LOCAL])

    def test_a_built_package_carries_every_yaml_file(self):
        """What ``package-data`` selects is every prompt file and the configuration: the files a wheel must hold.

        The patterns are applied as setuptools applies them, to the package's
        own directory. A real wheel was built and installed to confirm it; this
        keeps a file added later from being left out of one.
        """
        import tomllib
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        patterns = project["tool"]["setuptools"]["package-data"]["kherad"]
        shipped = {path for pattern in patterns for path in PACKAGE.glob(pattern)}
        wanted = {path for path in PACKAGE.rglob("*") if path.suffix in {".yaml", ".yml"}}
        self.assertEqual(sorted(shipped), sorted(wanted))
        self.assertIn(DEFAULTS, shipped)
        self.assertIn("pyyaml", "".join(project["project"]["dependencies"]))
        self.assertNotIn("pyyaml", "".join(project["project"]["optional-dependencies"]["dev"]),
                         "declared once, where the package needs it")


if __name__ == "__main__":
    unittest.main()

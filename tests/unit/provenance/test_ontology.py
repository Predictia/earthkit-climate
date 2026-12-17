# SPDX-FileCopyrightText: 2026 European Centre for Medium-Range Weather Forecasts (ECMWF)
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
from rdflib import Graph, Namespace
from rdflib.namespace import OWL, RDF

BASE_NS = Namespace("http://w3id.org/c3s/wpd-provenance#")
ONTOLOGY_DIR = Path(__file__).resolve().parents[3] / "src" / "earthkit" / "climate" / "provenance" / "ontology"
ONTOLOGY_PATH = ONTOLOGY_DIR / "climate_indicators.ttl"


@pytest.fixture(scope="module")
def ontology_graph() -> Graph:
    """
    Load the base climate indicators ontology into an RDF graph.

    Parses the Turtle ontology file from the package source tree
    and returns the populated graph for structural assertions.

    Returns
    -------
    Graph
        Parsed RDF graph containing the ontology triples.
    """
    graph = Graph()
    graph.parse(ONTOLOGY_PATH, format="turtle")
    return graph


@pytest.fixture(scope="module")
def combined_graph() -> Graph:
    """
    Load all Turtle ontology and individual files into one RDF graph.

    Recursively parses every ``.ttl`` file under the ontology directory
    so cross-file links between schema, vocabulary, and domain indicators
    can be verified together.

    Returns
    -------
    Graph
        Combined RDF graph containing all schema and individual triples.
    """
    graph = Graph()
    for ttl_file in sorted(ONTOLOGY_DIR.rglob("*.ttl")):
        graph.parse(ttl_file, format="turtle")
    return graph


def test_ontology_parses_cleanly(ontology_graph: Graph) -> None:
    """
    Verify that the ontology file parses and declares an OWL ontology.

    Checks that the parsed graph is non-empty and contains the
    expected ``owl:Ontology`` declaration.

    Parameters
    ----------
    ontology_graph : Graph
        Parsed RDF graph of the climate indicators ontology.

    Returns
    -------
    None
        This test asserts conditions and returns nothing.
    """
    assert len(ontology_graph) > 0
    ontologies = list(ontology_graph.subjects(RDF.type, OWL.Ontology))
    assert BASE_NS.ClimateIndexOntology in ontologies


def test_core_classes_exist(ontology_graph: Graph) -> None:
    """
    Verify that all core ontology classes are defined.

    Checks the presence of domain, condition, and computation classes
    specified by the provenance ontology schema.

    Parameters
    ----------
    ontology_graph : Graph
        Parsed RDF graph of the climate indicators ontology.

    Returns
    -------
    None
        This test asserts conditions and returns nothing.
    """
    expected_classes: list[str] = [
        "Indicator",
        "Variable",
        "Unit",
        "TimePeriod",
        "Threshold",
        "Condition",
        "AtomicCondition",
        "CompositeCondition",
        "Computation",
        "ComputationStep",
        "AggregationComputation",
        "PercentileComputation",
        "DurationComputation",
        "EventDetectionComputation",
        "AggregationFunction",
        "LogicalOperator",
    ]
    defined_classes = set(ontology_graph.subjects(RDF.type, OWL.Class))
    for class_name in expected_classes:
        assert BASE_NS[class_name] in defined_classes


def test_core_properties_and_vocabulary_exist(ontology_graph: Graph) -> None:
    """
    Verify core properties and controlled vocabulary individuals.

    Checks that key object properties, datatype properties, and base
    vocabulary individuals are declared in the ontology graph.

    Parameters
    ----------
    ontology_graph : Graph
        Parsed RDF graph of the climate indicators ontology.

    Returns
    -------
    None
        This test asserts conditions and returns nothing.
    """
    expected_object_props: list[str] = [
        "definedByComputation",
        "consumesVariable",
        "hasInputVariable",
        "dependsOnReferencePeriod",
        "hasReferencePeriod",
        "hasCondition",
        "usesThreshold",
        "appliesToVariable",
        "hasSubCondition",
        "hasLogicalOperator",
        "usesAggregationFunction",
        "hasUnit",
        "hasStep",
        "nextStep",
        "executesComputation",
    ]
    defined_obj_props = set(ontology_graph.subjects(RDF.type, OWL.ObjectProperty))
    for prop_name in expected_object_props:
        assert BASE_NS[prop_name] in defined_obj_props

    expected_data_props: list[str] = [
        "comparisonOperator",
        "startDate",
        "endDate",
        "minimumDuration",
        "interruptionTolerance",
        "percentileValue",
        "standardName",
        "thresholdValue",
        "stepOrder",
    ]
    defined_data_props = set(ontology_graph.subjects(RDF.type, OWL.DatatypeProperty))
    for prop_name in expected_data_props:
        assert BASE_NS[prop_name] in defined_data_props

    expected_individuals: list[str] = [
        "AND",
        "OR",
        "NOT",
        "count",
        "maximum",
        "mean",
        "minimum",
        "sum",
    ]
    defined_individuals = set(ontology_graph.subjects(RDF.type, OWL.NamedIndividual))
    for ind_name in expected_individuals:
        assert BASE_NS[ind_name] in defined_individuals


def test_all_indicators_are_complete(combined_graph: Graph) -> None:
    """
    Verify that every defined indicator links to computation, variable, and unit.

    Checks that all ``:Indicator`` individuals across all domain Turtle files
    declare their defining computation (of a concrete subclass), input
    variable, and unit.

    Parameters
    ----------
    combined_graph : Graph
        Combined RDF graph containing the base ontology and all indicators.

    Returns
    -------
    None
        This test asserts conditions and returns nothing.
    """
    expected_indicators: list[str] = [
        "FrostDays",
        "SummerDays",
        "RX1day",
        "TX90p",
        "CDD",
        "HeatwaveIndex",
        "DDnorth",
        "CD",
        "SD",
        "SeaIceArea",
        "SeaIceExtent",
    ]
    concrete_computations = {
        BASE_NS.AggregationComputation,
        BASE_NS.PercentileComputation,
        BASE_NS.DurationComputation,
        BASE_NS.EventDetectionComputation,
    }

    indicators = set(combined_graph.subjects(RDF.type, BASE_NS.Indicator))
    assert len(indicators) >= 66
    for name in expected_indicators:
        assert BASE_NS[name] in indicators

    for ind in indicators:
        computations = list(combined_graph.objects(ind, BASE_NS.definedByComputation))
        variables = list(combined_graph.objects(ind, BASE_NS.hasInputVariable))
        units = list(combined_graph.objects(ind, BASE_NS.hasUnit))

        assert len(computations) >= 1, f"{ind} missing definedByComputation"
        assert len(variables) >= 1, f"{ind} missing hasInputVariable"
        assert len(units) >= 1, f"{ind} missing hasUnit"

        comp_types = set(combined_graph.objects(computations[0], RDF.type))
        assert comp_types & concrete_computations, f"{ind} computation has no concrete type"

# Copyright (c) 2021-2025 Air Systems Research Center, Acquisition, Technology & Logistics Agency(ATLA)
import os
import json


def getUserAgentClass(args=None):
    """1 機につき 1 つの階層型エージェント。中身は当面ルールベース実装。"""
    del args
    from .agent import HierarchicalRuleAgent
    return HierarchicalRuleAgent


def getUserAgentModelConfig(args=None):
    configs = json.load(open(os.path.join(os.path.dirname(__file__), "config.json"), "r"))
    model_type = "Fixed"
    if args is not None:
        model_type = args.get("type", model_type)
    return configs.get(model_type, "Fixed")


def isUserAgentSingleAsset(args=None):
    del args
    return True


def getUserPolicy(args=None):
    """行動は Agent.deploy / control 側で決める。ポリシーの action は使わない。"""
    del args
    from ASRCAISim1.policy import StandalonePolicy

    class DummyPolicy(StandalonePolicy):
        def step(self, observation, reward, done, info, agentFullName, observation_space, action_space):
            return None

    return DummyPolicy()


def getBlueInitialState(args=None):
    del args
    return [
        {"pos": [-5000.0, 20000.0, -10000.0], "vel": 270.0, "heading": 270.0},
        {"pos": [5000.0, 20000.0, -10000.0], "vel": 270.0, "heading": 270.0},
    ]

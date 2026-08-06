from __future__ import annotations

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCENE_PATH = ROOT / "Scenes" / "Main.scene"


def walk_entities(entities):
    for entity in entities:
        yield entity
        yield from walk_entities(entity.get("children", []))


class SpiderSceneModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scene = json.loads(SCENE_PATH.read_text())["scene"]
        cls.entities = list(walk_entities(cls.scene["entities"]))
        cls.components = [
            component
            for entity in cls.entities
            for component in entity.get("components", [])
        ]

    def test_morphology_has_six_feet_and_two_hands(self) -> None:
        names = [entity["name"] for entity in self.entities]
        self.assertEqual(sum(name.endswith("Foot Effector") for name in names), 6)
        self.assertEqual(sum(name.endswith("Hand Effector") for name in names), 2)

    def test_support_legs_have_three_dof_and_arms_have_two(self) -> None:
        types = [component["type"] for component in self.components]
        self.assertEqual(types.count("RotatorComponent"), 22)
        self.assertEqual(types.count("FEMArticulationMotorComponent"), 22)
        self.assertEqual(types.count("FEMJointServoComponent"), 22)

        names = [entity["name"] for entity in self.entities]
        self.assertEqual(sum(name.endswith("Coxa Yaw") for name in names), 6)
        self.assertEqual(sum(name.endswith("Hip Pitch") for name in names), 6)
        self.assertEqual(sum(name.endswith("Knee Pitch") for name in names), 6)
        self.assertEqual(sum(name.endswith("Coxa Link") for name in names), 6)

    def test_only_support_feet_own_sphere_colliders(self) -> None:
        contact_entities = []
        for entity in self.entities:
            colliders = [
                component
                for component in entity.get("components", [])
                if component["type"] == "ColliderComponent"
                and component["data"]["collider_type"] == "Sphere"
            ]
            if colliders:
                contact_entities.append(entity["name"])
        self.assertEqual(len(contact_entities), 6)
        self.assertTrue(all(name.endswith("Foot Effector") for name in contact_entities))

    def test_free_base_and_single_physics_world(self) -> None:
        fem_articulations = [
            component
            for component in self.components
            if component["type"] == "FEMArticulationComponent"
        ]
        worlds = [
            component
            for component in self.components
            if component["type"] == "FEMPhysicsWorldComponent"
        ]
        self.assertEqual(len(fem_articulations), 1)
        self.assertEqual(fem_articulations[0]["data"]["base_mode"], 1.0)
        self.assertEqual(len(worlds), 1)
        self.assertEqual(worlds[0]["data"]["gravity"], [0.0, 0.0, -9.81])

    def test_floating_fem_model_has_no_competing_kinematic_owner(self) -> None:
        # Termin's shared ArticulationComponent path currently owns fixed-base
        # models.  A floating FEM base must compile its own topology.
        types = [component["type"] for component in self.components]
        self.assertNotIn("ArticulationComponent", types)

    def test_support_legs_use_actuated_splayed_coxa(self) -> None:
        coxa_joints = [
            entity
            for entity in self.entities
            if entity["name"].endswith("Coxa Yaw")
        ]
        self.assertEqual(len(coxa_joints), 6)
        coordinates = []
        for coxa in coxa_joints:
            rotator = next(
                component
                for component in coxa["components"]
                if component["type"] == "RotatorComponent"
            )
            coordinates.append(abs(rotator["data"]["coordinate"][0]))
            self.assertEqual(rotator["data"]["axis"], [0.0, 0.0, 1.0])
            self.assertEqual(rotator["data"]["origin_rotation"], [0.0, 0.0, 0.0])
        self.assertEqual(sum(coordinate >= 40.0 for coordinate in coordinates), 4)
        self.assertEqual(sum(coordinate == 0.0 for coordinate in coordinates), 2)

        hip_coordinates = []
        for entity in self.entities:
            if not entity["name"].endswith("Hip Pitch"):
                continue
            rotator = next(
                component
                for component in entity["components"]
                if component["type"] == "RotatorComponent"
            )
            hip_coordinates.append(abs(rotator["data"]["coordinate"][0]))
        self.assertEqual(hip_coordinates, [55.0] * 6)

    def test_body_uses_two_level_visual_shell(self) -> None:
        body = next(entity for entity in self.entities if entity["name"] == "Spider Body")
        meshes = [
            component
            for component in body["components"]
            if component["type"] == "MeshComponent"
        ]
        self.assertEqual(len(meshes), 2)
        offsets = [mesh["data"]["mesh_offset_position"][2] for mesh in meshes]
        self.assertLess(offsets[0], 0.0)
        self.assertGreater(offsets[1], 0.0)
        for mesh in meshes:
            scale = mesh["data"]["mesh_offset_scale"]
            self.assertGreater(scale[1], scale[0])

    def test_front_and_rear_coxa_define_longitudinal_layout(self) -> None:
        coxa = {
            entity["name"]: entity
            for entity in self.entities
            if entity["name"].endswith("Coxa Yaw")
        }
        self.assertGreater(abs(coxa["Front Left Coxa Yaw"]["pose"]["position"][1]), 0.8)
        self.assertGreater(abs(coxa["Rear Right Coxa Yaw"]["pose"]["position"][1]), 0.8)
        self.assertLess(
            abs(coxa["Middle Left Coxa Yaw"]["pose"]["position"][0]),
            0.65,
        )

    def test_scene_owns_one_parametric_spider_builder(self) -> None:
        builders = [
            component
            for component in self.components
            if component["type"] == "SpiderBuilderComponent"
        ]
        self.assertEqual(len(builders), 1)
        data = builders[0]["data"]
        self.assertGreater(data["body_length"], data["body_width"])
        self.assertIn("coxa_length", data)
        self.assertIn("femur_length", data)
        self.assertIn("tibia_length", data)

        generator = next(
            entity for entity in self.entities if entity["name"] == "Spider Generator"
        )
        self.assertEqual(
            [child["name"] for child in generator.get("children", [])],
            ["Spider Body"],
        )


if __name__ == "__main__":
    unittest.main()

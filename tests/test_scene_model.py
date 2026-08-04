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

    def test_each_limb_has_two_actuated_joints(self) -> None:
        types = [component["type"] for component in self.components]
        self.assertEqual(types.count("RotatorComponent"), 16)
        self.assertEqual(types.count("FEMArticulationMotorComponent"), 16)
        self.assertEqual(types.count("FEMJointServoComponent"), 16)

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

    def test_support_legs_use_wide_splayed_stance(self) -> None:
        hips = [
            entity
            for entity in self.entities
            if entity["name"].endswith(" Hip")
        ]
        self.assertEqual(len(hips), 6)
        coordinates = []
        yawed_origins = 0
        for hip in hips:
            rotator = next(
                component
                for component in hip["components"]
                if component["type"] == "RotatorComponent"
            )
            coordinates.append(abs(rotator["data"]["coordinate"][0]))
            origin = rotator["data"]["origin_rotation"]
            self.assertEqual(len(origin), 3)
            if abs(origin[2]) > 0.01:
                yawed_origins += 1
        self.assertTrue(all(coordinate >= 55.0 for coordinate in coordinates))
        self.assertEqual(yawed_origins, 4)

    def test_body_uses_two_level_visual_shell(self) -> None:
        body = next(entity for entity in self.entities if entity["name"] == "Spider Body")
        meshes = [
            component
            for component in body["components"]
            if component["type"] == "MeshComponent"
        ]
        self.assertEqual(len(meshes), 2)
        offsets = [mesh["data"]["mesh_offset_position"][2] for mesh in meshes]
        self.assertEqual(offsets, [-0.1, 0.2])
        for mesh in meshes:
            scale = mesh["data"]["mesh_offset_scale"]
            self.assertGreater(scale[1], scale[0])

    def test_front_and_rear_hips_define_longitudinal_layout(self) -> None:
        hips = {
            entity["name"]: entity
            for entity in self.entities
            if entity["name"].endswith(" Hip")
        }
        self.assertEqual(abs(hips["Front Left Hip"]["pose"]["position"][1]), 0.85)
        self.assertEqual(abs(hips["Rear Right Hip"]["pose"]["position"][1]), 0.85)
        self.assertLess(
            abs(hips["Middle Left Hip"]["pose"]["position"][0]),
            0.65,
        )


if __name__ == "__main__":
    unittest.main()

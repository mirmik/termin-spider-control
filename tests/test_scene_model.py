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
        self.assertEqual(sum(name.endswith("Foot Contact") for name in names), 6)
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

    def test_saved_spiders_have_physical_joint_stops(self) -> None:
        for path in (ROOT / "Scenes").glob("*.scene"):
            scene = json.loads(path.read_text())["scene"]
            robots = [e for e in walk_entities(scene["entities"])
                      if any(c["type"] == "SpiderBuilderComponent" for c in e.get("components", []))]
            self.assertTrue(robots, path.name)
            for robot in robots:
                joints = 0
                for entity in walk_entities(robot["children"]):
                    components = {c["type"]: c["data"] for c in entity.get("components", [])}
                    if "RotatorComponent" not in components:
                        continue
                    joints += 1
                    with self.subTest(scene=path.stem, robot=robot["name"], joint=entity["name"]):
                        stops = components["FEMJointLimitComponent"]
                        self.assertTrue(stops["enabled"] and stops["minimum_enabled"] and stops["maximum_enabled"])
                        bounds = [stops["minimum_coordinate"], stops["maximum_coordinate"]]
                        value, *inspector_bounds = components["RotatorComponent"]["coordinate"]
                        self.assertEqual(inspector_bounds, bounds)
                        self.assertLessEqual(bounds[0], value)
                        self.assertLessEqual(value, bounds[1])
                        name = entity["name"]
                        if name.endswith("Knee Pitch"):
                            self.assertEqual(bounds, [-150., 0.] if "Left" in name else [0., 150.])
                        elif name.endswith("Hip Pitch"):
                            self.assertEqual(bounds, [-145., 145.])
                        elif name.endswith("Coxa Yaw"):
                            self.assertEqual(bounds, [-110., 110.])
                self.assertEqual(joints, 22, path.name)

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
        self.assertTrue(all(name.endswith("Foot Contact") for name in contact_entities))

        builder = next(
            component
            for component in self.components
            if component["type"] == "SpiderBuilderComponent"
        )["data"]
        contacts = [
            entity for entity in self.entities if entity["name"].endswith("Foot Contact")
        ]
        for contact in contacts:
            self.assertEqual(
                contact["pose"]["position"],
                [0.0, 0.0, -builder["foot_radius"]],
            )
            collider = next(
                component
                for component in contact["components"]
                if component["type"] == "ColliderComponent"
            )
            diameter = builder["contact_tip_radius"] * 2.0
            self.assertEqual(collider["data"]["box_size"], [diameter] * 3)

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
        self.assertEqual(worlds[0]["data"]["contact_friction_coefficient"], 0.7)
        self.assertEqual(self.scene["fixed_timestep"], 0.005)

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

    def test_saved_spiders_reference_the_articulated_meshes(self) -> None:
        asset_ids = {
            path.name.removesuffix(".obj.meta"): json.loads(path.read_text())["uuid"]
            for path in (ROOT / "Models/Spider").glob("*.obj.meta")
            if path.with_suffix("").is_file()
        }
        for path in (ROOT / "Scenes").glob("*.scene"):
            entities = json.loads(path.read_text())["scene"]["entities"]
            for body in (e for e in walk_entities(entities) if e["name"] == "Spider Body"):
                used = set()
                for part in walk_entities([body]):
                    if part["name"] == "Cargo" or part["name"].endswith("Foot Contact"):
                        continue
                    with self.subTest(scene=path.name, part=part["name"]):
                        mesh, = [c["data"]["mesh"] for c in part["components"]
                                 if c["type"] == "MeshComponent"]
                        self.assertEqual(mesh["uuid"], asset_ids[mesh["name"]])
                        used.add(mesh["name"])
                self.assertEqual(used, set(asset_ids), path.name)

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
        self.assertLess(data["contact_tip_radius"], data["foot_radius"])

        generator = next(
            entity for entity in self.entities if entity["name"] == "Spider Generator"
        )
        self.assertEqual(
            [child["name"] for child in generator.get("children", [])],
            ["Spider Body"],
        )

    def test_scene_owns_one_safe_body_pose_ik_controller(self) -> None:
        controllers = [
            component
            for component in self.components
            if component["type"] == "SpiderPoseIKComponent"
        ]
        self.assertEqual(len(controllers), 1)
        data = controllers[0]["data"]
        self.assertTrue(data["control_enabled"])
        self.assertFalse(data["demo_enabled"])
        self.assertEqual(data["target_offset"], [0.0, 0.0, 0.0])
        self.assertEqual(data["target_rotation_degrees"], [0.0, 0.0, 0.0])
        self.assertEqual(data["ik_rate_hz"], 50.0)
        self.assertEqual(data["settle_time"], 5.0)


if __name__ == "__main__":
    unittest.main()

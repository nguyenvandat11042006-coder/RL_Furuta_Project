with open(r"C:\RL_Furuta_Project\furuta_env.py", "r", encoding="utf-8") as f:
    code = f.read()

old_setup_start = code.index("    def _setup_scene(self) -> None:")
old_setup_end = code.index("    def _randomize_link_masses(self) -> None:")

new_setup_method = '''    def _setup_scene(self) -> None:
        """Khởi tạo tài nguyên USD, mặt sàn, ánh sáng và nhân bản 64 môi trường bằng Pixar USD Sdf."""
        from pxr import Sdf, UsdGeom, Gf

        usd_path = ensure_furuta_usd_exists(self.cfg.urdf_path, self.cfg.usd_dir)
        stage = omni.usd.get_context().get_stage()

        # 1. Tạo Xform gốc /World/envs/env_0 và spawn robot mẫu vào env_0
        UsdGeom.Xform.Define(stage, "/World/envs")
        env0_xform = UsdGeom.Xform.Define(stage, "/World/envs/env_0")
        env0_xform.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0))

        spawn_cfg = sim_utils.UsdFileCfg(
            usd_path=usd_path,
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=5.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=1,
            ),
        )
        spawn_cfg.func("/World/envs/env_0/FurutaPendulum", spawn_cfg, translation=(0.0, 0.0, 0.0))

        # 2. Gỡ bỏ UsdPhysics.DriveAPI trên khớp bị động arm_to_pendulum của env_0 trước khi nhân bản
        for prim in stage.Traverse():
            if prim.GetName() == "arm_to_pendulum" and prim.HasAPI(UsdPhysics.DriveAPI, "angular"):
                prim.RemoveAPI(UsdPhysics.DriveAPI, "angular")

        # 3. Nhân bản siêu tốc env_0 -> env_1 ... env_{num_envs-1} theo lưới vuông bằng Sdf.CopySpec
        num_envs = self.cfg.scene.num_envs
        spacing = self.cfg.scene.env_spacing
        num_per_row = int(math.ceil(math.sqrt(num_envs)))
        root_layer = stage.GetRootLayer()

        with Sdf.ChangeBlock():
            for i in range(num_envs):
                row = i // num_per_row
                col = i % num_per_row
                x_pos = float((row - (num_per_row - 1) / 2.0) * spacing)
                y_pos = float((col - (num_per_row - 1) / 2.0) * spacing)
                target_path = f"/World/envs/env_{i}"
                if i > 0:
                    Sdf.CopySpec(root_layer, Sdf.Path("/World/envs/env_0"), root_layer, Sdf.Path(target_path))

        # Cập nhật tọa độ vị trí lưới (x, y, 0) cho từng môi trường
        for i in range(num_envs):
            row = i // num_per_row
            col = i % num_per_row
            x_pos = float((row - (num_per_row - 1) / 2.0) * spacing)
            y_pos = float((col - (num_per_row - 1) / 2.0) * spacing)
            xform = UsdGeom.Xformable(stage.GetPrimAtPath(f"/World/envs/env_{i}"))
            translate_ops = [op for op in xform.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeTranslate]
            if translate_ops:
                translate_ops[0].Set(Gf.Vec3d(x_pos, y_pos, 0.0))
            else:
                xform.AddTranslateOp().Set(Gf.Vec3d(x_pos, y_pos, 0.0))

        # 4. Khởi tạo Articulation gắn vào toàn bộ 64 prim /World/envs/env_.*/FurutaPendulum
        robot_cfg = ArticulationCfg(
            prim_path="/World/envs/env_.*/FurutaPendulum",
            spawn=None,
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.0, 0.0, 0.0),
                joint_pos={
                    "base_to_arm": 0.0,
                    "arm_to_pendulum": math.pi,
                },
                joint_vel={".*": 0.0},
            ),
            actuators={
                "stepper_arm": ImplicitActuatorCfg(
                    joint_names_expr=["base_to_arm"],
                    actuator_effort_limit=0.4,
                    actuator_velocity_limit=10.0,
                    stiffness=0.0,
                    damping=2.0,
                ),
                "pendulum_passive": ImplicitActuatorCfg(
                    joint_names_expr=["arm_to_pendulum"],
                    actuator_effort_limit=0.0,
                    actuator_velocity_limit=100.0,
                    stiffness=0.0,
                    damping=0.0,
                ),
            },
        )
        self.robot = Articulation(robot_cfg)

        # 5. Tạo mặt phẳng sàn, đăng ký robot và thêm nguồn sáng DomeLight
        ground_cfg = sim_utils.GroundPlaneCfg()
        ground_cfg.func("/World/defaultGroundPlane", ground_cfg)

        self.scene.articulations["robot"] = self.robot

        if not stage.GetPrimAtPath("/World/Light").IsValid():
            light_cfg = sim_utils.DomeLightCfg(intensity=2500.0, color=(0.9, 0.9, 0.95))
            light_cfg.func("/World/Light", light_cfg)

'''

code = code[:old_setup_start] + new_setup_method + code[old_setup_end:]

with open(r"C:\RL_Furuta_Project\furuta_env.py", "w", encoding="utf-8") as f:
    f.write(code)

print("DA CAP NHAT NHAN BAN Sdf.CopySpec THUAN USD THANH CONG!")
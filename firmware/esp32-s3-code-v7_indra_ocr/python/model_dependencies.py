Import("env")

files = ("model.espdl", "rec.espdl", "test.bin", "extra.bin")
env.Depends("$BUILD_DIR/src/model.S.o", [f"$PROJECT_DIR/data/{name}" for name in files])

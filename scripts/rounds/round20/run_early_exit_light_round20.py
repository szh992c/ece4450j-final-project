"""兼容入口；实际实现保留在原模块。"""
import runpy

if __name__ == "__main__":
    runpy.run_module("scripts.run_early_exit_light_round20", run_name="__main__")

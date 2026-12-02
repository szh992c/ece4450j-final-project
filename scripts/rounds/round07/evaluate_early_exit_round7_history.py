"""兼容入口；实际实现保留在原模块。"""
import runpy

if __name__ == "__main__":
    runpy.run_module("scripts.evaluate_early_exit_round7_history", run_name="__main__")

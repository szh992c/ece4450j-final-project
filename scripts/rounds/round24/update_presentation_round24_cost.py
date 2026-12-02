"""兼容入口；实际实现保留在原模块。"""
import runpy

if __name__ == "__main__":
    runpy.run_module("scripts.update_presentation_round24_cost", run_name="__main__")

"""训练期数据视图：把 get_client_test_loader 重定向到 validation。

这样各算法内部（周期评估、SL leader 选举、best_* 统计）不需要改动，
训练期自动使用 validation；最终测试仍由实验脚本用原始 loader 调用一次。
"""


class ValidationLoaderView:
    def __init__(self, loader):
        self._loader = loader

    def __getattr__(self, name):
        return getattr(self._loader, name)

    def get_client_test_loader(self, client_id):
        return self._loader.get_client_val_loader(client_id)

    def clone(self):
        return ValidationLoaderView(self._loader.clone())

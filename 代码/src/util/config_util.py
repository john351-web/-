# Author: Bingxin Ke
# Last modified: 2024-02-14

import omegaconf
from omegaconf import OmegaConf


def recursive_load_config(config_path: str) -> OmegaConf:
    conf = OmegaConf.load(config_path)

    output_conf = OmegaConf.create({})

    # Load base config. Later configs on the list will overwrite previous
    base_configs = conf.get("base_config", default_value=None)
    if base_configs is not None:
        assert isinstance(base_configs, omegaconf.listconfig.ListConfig)
        for _path in base_configs:
            assert (
                _path != config_path
            ), "Circulate merging, base_config should not include itself."
            _base_conf = recursive_load_config(_path)
            output_conf = OmegaConf.merge(output_conf, _base_conf)

    # Merge configs and overwrite values
    output_conf = OmegaConf.merge(output_conf, conf)

    return output_conf


def find_value_in_omegaconf(search_key, config):
    #在一个 OmegaConf 配置对象中递归查找指定键的值
    #search_key: 要查找的键
    #config: OmegaConf 的配置对象，可以是 DictConfig 或 ListConfig
    result_list = []

    if isinstance(config, omegaconf.DictConfig):
        #如果 config 是 DictConfig 类型，遍历字典的所有键值对
        for key, value in config.items():
            if key == search_key:
                result_list.append(value)
                #如果键等于 search_key，将值添加到 result_list 中
            elif isinstance(value, (omegaconf.DictConfig, omegaconf.ListConfig)):
                #如果值是 DictConfig 或 ListConfig 类型
                result_list.extend(find_value_in_omegaconf(search_key, value))
                #递归调用 find_value_in_omegaconf，并将返回的结果添加到 result_list 中
    elif isinstance(config, omegaconf.ListConfig):
        #如果 config 是 ListConfig 类型，遍历列表的所有元素
        for item in config:
            if isinstance(item, (omegaconf.DictConfig, omegaconf.ListConfig)):
                result_list.extend(find_value_in_omegaconf(search_key, item))
                #如果元素是 DictConfig 或 ListConfig 类型，
                #递归调用 find_value_in_omegaconf，并将返回的结果添加到 result_list 中

    return result_list


if "__main__" == __name__:
    conf = recursive_load_config("config/train_base.yaml")
    print(OmegaConf.to_yaml(conf))

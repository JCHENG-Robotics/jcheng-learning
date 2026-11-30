from setuptools import setup

package_name = "jcheng_learning_inference"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", ["config/inference.yaml"]),
    ],
    install_requires=["setuptools"],
    tests_require=["pytest"],
    zip_safe=True,
    maintainer="JerichoCheng",
    maintainer_email="chengkewei77@gmail.com",
    description="Thin ROS 2 Jazzy wrapper publishing bounded SkillIntent proposals.",
    license="Proprietary (license review pending; no LICENSE file)",
    entry_points={
        "console_scripts": [
            "inference_node = jcheng_learning_inference.node:main",
        ],
    },
)

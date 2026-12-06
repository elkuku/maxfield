from setuptools import setup

setup(
    name='maxfield',
    version='4.0',
    description='Ingress Maxfield: An Ingress Linking and Fielding Strategy Generator',
    author='Trey V. Wenger',
    author_email='tvwenger@gmail.com',
    packages=['maxfield'],
    python_requires='>=3.9',
    install_requires=['numpy', 'networkx', 'scipy', 'ortools>=9.5',
                      'matplotlib', 'imageio>=2.28', 'pygifsicle'],
    extras_require={'test': ['pytest']},
    scripts=['bin/maxfield-plan'],
)

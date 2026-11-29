# Practical workflow at Mitaka

Purposes of document is to provide a step-by-step instruction for PFS observation preparation at Mitaka. 



## Config files

To run the integration code, it is necessary to create a configuration file that contains the required information and default settings. 

To create a configuration file by automatically retrieving the necessary information, follow the steps below.

1. Login to the Mitaka server using the following command:

```
ssh -L 5000:127.0.0.1:5000 [username]@[IP]
```
(Replace `username` to your login name and `IP` to the IP address of the Mitaka server)

2. Activate the environment
```
source /data_pde01/work/pfs/packages/miniconda3/etc/profile.d/conda.sh 
conda activate sciop_test 
```

3. In your local web browser, open:

```
http://127.0.0.1:5000/pfs_config_app
```

4. Edit the parameters. See below for the required settings for each of [queue](#run-wide-simulation-for-queue) and [classical](#classical) modes. 




## Run-wide simulation for queue


Purposes of the run-wide simulation are:
- Create an observation schedule for a given run, taking into account submitted targets and their completion rate (achived / allocated fiber hours). 
- Identify any gaps in a nightly observing plan. 
- Review the created designs to identify any issues in planned field. 

### Workflow overview
1. Create a config file. Upload it to `pde_ana03` server.
2. Setup the environment at `pde_ana03` server 
3. Run the code 
4. Validate the results


### Detailed steps

1. Follow [Config files](#config-files) to open the web tool to edit the configuration file.


2. Choose `queue` under the `Select mode` window. The proposal ID will be `SXXX-999QN` , which is the common ID for all the queue programs.
Observation durations are automatically queried from 
`https://www1.subaru.nao.ac.jp/operation/opecenter/ObsProgramS26A.html`.

After modifying the parameters, save the config file with a name `*.toml` 
in the `pde_ana03` server.

    Note: By defult, the tool save the `*.toml` file under 
    ```
    /data_pde01/work/pfs/source/sciops/pfs_obsproc_planning_tools/examples/config_example.toml 
    ```

3. Create a new work directory and place the configuration file under it.
 
 ```
 cd ~/pfs/obsproc/queue/work/s26b
 
 ```

4. Edit the configuration file

Make sure to have 

```
fiducialsAvoidDistance = 2.9
brokenCobrasMargin = 0.23

```
under `netflow` section. 


Also, 

```
[packages]
config_path = “/data_pde01/work/pfs/source/sciops/configs/config_database.toml”

```


5. Run the pipeline

```
python3 test_ppp_qplanner_sfa_scripting.py

```

## Classical 









## Daily planning for Queue mode 

## Post-run summary 








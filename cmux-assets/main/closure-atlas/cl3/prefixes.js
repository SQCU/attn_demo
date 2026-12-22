const observationTSV = `name	mode	header	offset	body	root	middle	leaves	serial	stages	silent	scope	operation	owner	anchor	choices
implicit	staged	74	0	01 08 02 06 10 02 00 01 30 22	?	?,?	?,?,?,?	ff ff 09	0	0	sites	count	0	-	00–01
implicit	staged	74	1	01 08 02 06 10 02 00 01 30 22	*	?,?	?,?,?,?	ff 09 01	0	0	value	rank	0	0	00–ff
implicit	staged	74	2	01 08 02 06 10 02 00 01 30 22	5	?,?	?,?,?,?	09 01 08	1	0	sites	count	1	-	00–02
implicit	staged	74	3	01 08 02 06 10 02 00 01 30 22	5	*,*	?,?,?,?	01 08 02	1	0	value	rank	1	0	00–ff
implicit	staged	74	4	01 08 02 06 10 02 00 01 30 22	5	4,*	?,?,?,?	08 02 06	1	0	value	rank	1	1	00–ff
implicit	staged	74	5	01 08 02 06 10 02 00 01 30 22	5	4,9	?,?,?,?	02 06 10	2	0	sites	count	2	-	00–04
implicit	staged	74	6	01 08 02 06 10 02 00 01 30 22	5	4,9	?,?,?,?	06 10 02	2	0	sites	gap	2	0	00–02
implicit	staged	74	7	01 08 02 06 10 02 00 01 30 22	5	4,9	?,?,?,?	10 02 00	2	0	sites	length	2	0	00–01
implicit	staged	74	8	01 08 02 06 10 02 00 01 30 22	5	4,9	*,*,.,.	02 00 01	2	0	value	rank	2	0	00–ff
implicit	staged	74	9	01 08 02 06 10 02 00 01 30 22	5	4,9	25,*,.,.	00 01 30	2	0	value	rank	2	1	00–ff
implicit	staged	74	10	01 08 02 06 10 02 00 01 30 22	5	4,9	25,18,.,.	01 30 22	3	0	-	-	-	-	-
shuffled	staged	84	0	01 08 02 06 10 02 00 01 30 22	?	?,?	?,?,?,?	03 06 05	0	0	sites	count	0	-	00–01
shuffled	staged	84	1	01 08 02 06 10 02 00 01 30 22	*	?,?	?,?,?,?	06 05 01	0	0	value	rank	0	0	00–ff
shuffled	staged	84	2	01 08 02 06 10 02 00 01 30 22	5	?,?	?,?,?,?	05 01 08	1	0	sites	count	1	-	00–02
shuffled	staged	84	3	01 08 02 06 10 02 00 01 30 22	5	*,*	?,?,?,?	01 08 02	1	0	value	rank	1	0	00–ff
shuffled	staged	84	4	01 08 02 06 10 02 00 01 30 22	5	4,*	?,?,?,?	08 02 06	1	0	value	rank	1	1	00–ff
shuffled	staged	84	5	01 08 02 06 10 02 00 01 30 22	5	4,9	?,?,?,?	02 06 10	2	0	sites	count	2	-	00–04
shuffled	staged	84	6	01 08 02 06 10 02 00 01 30 22	5	4,9	?,?,?,?	06 10 02	2	0	sites	gap	2	0	00–02
shuffled	staged	84	7	01 08 02 06 10 02 00 01 30 22	5	4,9	?,?,?,?	10 02 00	2	0	sites	length	2	0	00–01
shuffled	staged	84	8	01 08 02 06 10 02 00 01 30 22	5	4,9	*,*,.,.	02 00 01	2	0	value	rank	2	0	00–ff
shuffled	staged	84	9	01 08 02 06 10 02 00 01 30 22	5	4,9	25,*,.,.	00 01 30	2	0	value	rank	2	1	00–ff
shuffled	staged	84	10	01 08 02 06 10 02 00 01 30 22	5	4,9	25,18,.,.	01 30 22	3	0	-	-	-	-	-
presence-31	staged	67	0	01 02 02 00 01	?	?,?	?,?,?,?	01 03 07	0	0	sites	count	0	-	00–01
presence-31	staged	67	1	01 02 02 00 01	1	?,?	?,?,?,?	03 07 01	1	1	sites	count	1	-	00–02
presence-31	staged	67	2	01 02 02 00 01	1	1,1	?,?,?,?	07 01 02	2	3	sites	count	2	-	00–04
presence-31	staged	67	3	01 02 02 00 01	1	1,1	?,?,?,?	01 02 02	2	3	sites	gap	2	0	00–02
presence-31	staged	67	4	01 02 02 00 01	1	1,1	?,?,?,?	02 02 00	2	3	sites	length	2	0	00–01
presence-31	staged	67	5	01 02 02 00 01	1	1,1	1,1,.,.	02 00 01	3	5	-	-	-	-	-
presence-55	staged	67	0	01 02 02 01 01	?	?,?	?,?,?,?	01 03 07	0	0	sites	count	0	-	00–01
presence-55	staged	67	1	01 02 02 01 01	1	?,?	?,?,?,?	03 07 01	1	1	sites	count	1	-	00–02
presence-55	staged	67	2	01 02 02 01 01	1	1,1	?,?,?,?	07 01 02	2	3	sites	count	2	-	00–04
presence-55	staged	67	3	01 02 02 01 01	1	1,1	?,?,?,?	01 02 02	2	3	sites	gap	2	0	00–02
presence-55	staged	67	4	01 02 02 01 01	1	1,1	?,?,?,?	02 02 01	2	3	sites	length	2	1	00–01
presence-55	staged	67	5	01 02 02 01 01	1	1,1	.,1,1,.	02 01 01	3	5	-	-	-	-	-
measured-214	staged	69	0	01 00 02 01 01 02 00 01 00 01	?	?,?	?,?,?,?	01 03 07	0	0	sites	count	0	-	00–01
measured-214	staged	69	1	01 00 02 01 01 02 00 01 00 01	*	?,?	?,?,?,?	03 07 01	0	0	value	rank	0	0	00–01
measured-214	staged	69	2	01 00 02 01 01 02 00 01 00 01	0	?,?	?,?,?,?	07 01 00	1	0	sites	count	1	-	00–02
measured-214	staged	69	3	01 00 02 01 01 02 00 01 00 01	0	*,*	?,?,?,?	01 00 02	1	0	value	rank	1	0	00–01
measured-214	staged	69	4	01 00 02 01 01 02 00 01 00 01	0	1,*	?,?,?,?	00 02 01	1	0	value	rank	1	1	00–01
measured-214	staged	69	5	01 00 02 01 01 02 00 01 00 01	0	1,1	?,?,?,?	02 01 01	2	0	sites	count	2	-	00–04
measured-214	staged	69	6	01 00 02 01 01 02 00 01 00 01	0	1,1	?,?,?,?	01 01 02	2	0	sites	gap	2	0	00–02
measured-214	staged	69	7	01 00 02 01 01 02 00 01 00 01	0	1,1	?,?,?,?	01 02 00	2	0	sites	length	2	0	00–01
measured-214	staged	69	8	01 00 02 01 01 02 00 01 00 01	0	1,1	*,*,.,.	02 00 01	2	0	value	rank	2	0	00–01
measured-214	staged	69	9	01 00 02 01 01 02 00 01 00 01	0	1,1	0,*,.,.	00 01 00	2	0	value	rank	2	1	00–01
measured-214	staged	69	10	01 00 02 01 01 02 00 01 00 01	0	1,1	0,1,.,.	01 00 01	3	0	-	-	-	-	-
implicit	whole	74	0	03 02 02 00 01 08 06 10 30 22	?	?,?	?,?,?,?	ff ff 09	0	0	sections	count	0	-	00–03
implicit	whole	74	1	03 02 02 00 01 08 06 10 30 22	?	?,?	?,?,?,?	ff 09 03	0	0	sites	count	1	-	01–02
implicit	whole	74	2	03 02 02 00 01 08 06 10 30 22	?	?,?	?,?,?,?	09 03 02	0	0	sites	count	2	-	01–04
implicit	whole	74	3	03 02 02 00 01 08 06 10 30 22	?	?,?	?,?,?,?	03 02 02	0	0	sites	gap	2	0	00–02
implicit	whole	74	4	03 02 02 00 01 08 06 10 30 22	?	?,?	?,?,?,?	02 02 00	0	0	sites	length	2	0	00–01
implicit	whole	74	5	03 02 02 00 01 08 06 10 30 22	*	*,*	*,*,.,.	02 00 01	0	0	value	rank	0	0	00–ff
implicit	whole	74	6	03 02 02 00 01 08 06 10 30 22	5	*,*	*,*,.,.	00 01 08	0	0	value	rank	1	0	00–ff
implicit	whole	74	7	03 02 02 00 01 08 06 10 30 22	5	4,*	*,*,.,.	01 08 06	0	0	value	rank	1	1	00–ff
implicit	whole	74	8	03 02 02 00 01 08 06 10 30 22	5	4,9	*,*,.,.	08 06 10	0	0	value	rank	2	0	00–ff
implicit	whole	74	9	03 02 02 00 01 08 06 10 30 22	5	4,9	25,*,.,.	06 10 30	0	0	value	rank	2	1	00–ff
implicit	whole	74	10	03 02 02 00 01 08 06 10 30 22	5	4,9	25,18,.,.	10 30 22	1	0	-	-	-	-	-
shuffled	whole	84	0	03 02 02 00 01 08 06 10 30 22	?	?,?	?,?,?,?	03 06 05	0	0	sections	count	0	-	00–03
shuffled	whole	84	1	03 02 02 00 01 08 06 10 30 22	?	?,?	?,?,?,?	06 05 03	0	0	sites	count	1	-	01–02
shuffled	whole	84	2	03 02 02 00 01 08 06 10 30 22	?	?,?	?,?,?,?	05 03 02	0	0	sites	count	2	-	01–04
shuffled	whole	84	3	03 02 02 00 01 08 06 10 30 22	?	?,?	?,?,?,?	03 02 02	0	0	sites	gap	2	0	00–02
shuffled	whole	84	4	03 02 02 00 01 08 06 10 30 22	?	?,?	?,?,?,?	02 02 00	0	0	sites	length	2	0	00–01
shuffled	whole	84	5	03 02 02 00 01 08 06 10 30 22	*	*,*	*,*,.,.	02 00 01	0	0	value	rank	0	0	00–ff
shuffled	whole	84	6	03 02 02 00 01 08 06 10 30 22	5	*,*	*,*,.,.	00 01 08	0	0	value	rank	1	0	00–ff
shuffled	whole	84	7	03 02 02 00 01 08 06 10 30 22	5	4,*	*,*,.,.	01 08 06	0	0	value	rank	1	1	00–ff
shuffled	whole	84	8	03 02 02 00 01 08 06 10 30 22	5	4,9	*,*,.,.	08 06 10	0	0	value	rank	2	0	00–ff
shuffled	whole	84	9	03 02 02 00 01 08 06 10 30 22	5	4,9	25,*,.,.	06 10 30	0	0	value	rank	2	1	00–ff
shuffled	whole	84	10	03 02 02 00 01 08 06 10 30 22	5	4,9	25,18,.,.	10 30 22	1	0	-	-	-	-	-
presence-31	whole	67	0	03 02 02 00 01	?	?,?	?,?,?,?	01 03 07	0	0	sections	count	0	-	00–03
presence-31	whole	67	1	03 02 02 00 01	?	?,?	?,?,?,?	03 07 03	0	0	sites	count	1	-	01–02
presence-31	whole	67	2	03 02 02 00 01	?	?,?	?,?,?,?	07 03 02	0	0	sites	count	2	-	01–04
presence-31	whole	67	3	03 02 02 00 01	?	?,?	?,?,?,?	03 02 02	0	0	sites	gap	2	0	00–02
presence-31	whole	67	4	03 02 02 00 01	?	?,?	?,?,?,?	02 02 00	0	0	sites	length	2	0	00–01
presence-31	whole	67	5	03 02 02 00 01	1	1,1	1,1,.,.	02 00 01	1	5	-	-	-	-	-
presence-55	whole	67	0	03 02 02 01 01	?	?,?	?,?,?,?	01 03 07	0	0	sections	count	0	-	00–03
presence-55	whole	67	1	03 02 02 01 01	?	?,?	?,?,?,?	03 07 03	0	0	sites	count	1	-	01–02
presence-55	whole	67	2	03 02 02 01 01	?	?,?	?,?,?,?	07 03 02	0	0	sites	count	2	-	01–04
presence-55	whole	67	3	03 02 02 01 01	?	?,?	?,?,?,?	03 02 02	0	0	sites	gap	2	0	00–02
presence-55	whole	67	4	03 02 02 01 01	?	?,?	?,?,?,?	02 02 01	0	0	sites	length	2	1	00–01
presence-55	whole	67	5	03 02 02 01 01	1	1,1	.,1,1,.	02 01 01	1	5	-	-	-	-	-
measured-214	whole	69	0	03 02 02 00 01 00 01 01 00 01	?	?,?	?,?,?,?	01 03 07	0	0	sections	count	0	-	00–03
measured-214	whole	69	1	03 02 02 00 01 00 01 01 00 01	?	?,?	?,?,?,?	03 07 03	0	0	sites	count	1	-	01–02
measured-214	whole	69	2	03 02 02 00 01 00 01 01 00 01	?	?,?	?,?,?,?	07 03 02	0	0	sites	count	2	-	01–04
measured-214	whole	69	3	03 02 02 00 01 00 01 01 00 01	?	?,?	?,?,?,?	03 02 02	0	0	sites	gap	2	0	00–02
measured-214	whole	69	4	03 02 02 00 01 00 01 01 00 01	?	?,?	?,?,?,?	02 02 00	0	0	sites	length	2	0	00–01
measured-214	whole	69	5	03 02 02 00 01 00 01 01 00 01	*	*,*	*,*,.,.	02 00 01	0	0	value	rank	0	0	00–01
measured-214	whole	69	6	03 02 02 00 01 00 01 01 00 01	0	*,*	*,*,.,.	00 01 00	0	0	value	rank	1	0	00–01
measured-214	whole	69	7	03 02 02 00 01 00 01 01 00 01	0	1,*	*,*,.,.	01 00 01	0	0	value	rank	1	1	00–01
measured-214	whole	69	8	03 02 02 00 01 00 01 01 00 01	0	1,1	*,*,.,.	00 01 01	0	0	value	rank	2	0	00–01
measured-214	whole	69	9	03 02 02 00 01 00 01 01 00 01	0	1,1	0,*,.,.	01 01 00	0	0	value	rank	2	1	00–01
measured-214	whole	69	10	03 02 02 00 01 00 01 01 00 01	0	1,1	0,1,.,.	01 00 01	1	0	-	-	-	-	-
`

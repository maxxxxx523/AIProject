#pragma once
#include <algorithm>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
/*
* 此文件对TASK类进行了声明
*/
class Task
{
public:
	friend class TaskManager;

	std::string getTimeString()const;


	Task() :ID(00000000), title("New Task"), discription("No Discription"), dueDate("2099-12-31 23:59"),
		priority(0), iscompleted(0), CreatedTime(time(nullptr)), DueTime(parseDate("2099-12-31 23:59")) {
	}

	Task(int id_, std::string title_, std::string dueDate_) :ID(id_), title(title_),
		discription("No Discription"), priority(0), dueDate(dueDate_), iscompleted(0),
		CreatedTime(time(nullptr)), DueTime(parseDate(dueDate_)) {
	}

	Task(int id_, std::string title_, std::string discription_, std::string dueDate_, int priority_) :
		ID(id_), title(title_), discription(discription_), priority(priority_),
		dueDate(dueDate_), iscompleted(0), CreatedTime(time(nullptr)), DueTime(parseDate(dueDate_)) {
	}

	void PrintInfo()const;
	int getID()const;

	// 阶段四：数据持久化 —— JSON 序列化/反序列化
	std::string toJson() const;
	static Task fromJson(const std::string& json);


private:
	int ID;
	std::string title;
	std::string discription;
	std::string dueDate;//格式 20XX-XX-XX xx:xx
	int priority;//1-low 2-medium 3-high 0-未定级
	bool iscompleted;
	time_t CreatedTime;
	time_t DueTime;//time_t格式的截止时间

	void markCompleted(int state); //- 标记完成
	time_t parseDate(const std::string& dateStr) const;
	void add_discription(std::string Discription);
};

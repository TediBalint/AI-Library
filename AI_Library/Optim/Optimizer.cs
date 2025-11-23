using AI_Library.Model.Engine;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Optim
{
	public abstract class Optimizer
	{
		protected List<Value> parameters;
		public double lr;
		protected Regularization regularization;
		protected Optimizer(List<Value> _parameters, double _lr = 0.01, Regularization _regularization = Regularization.None)
		{
			parameters = _parameters;
			lr = _lr;
			regularization = _regularization;
		}
		public void PrintParameters()
		{
			foreach (Value param in parameters) Console.WriteLine(param);
		}
		public abstract void step();
		public void zero_grad()
		{
			foreach (Value param in parameters)
			{
				param.grad = 0.0;
			}
		}
		protected double L2Norm
		{
			get
			{
				double output = 0;
				foreach (Value param in parameters) if (param.label == "w") output += param.data * param.data;
				return output;
			}
		}
		protected double L1Norm
		{
			get
			{
				double output = 0;
				foreach (Value param in parameters) if (param.label == "w") output += param.data;
				return output;
			}
		}
	}
	public enum Regularization
	{
		None,
		L1,
		L2
	};
}
